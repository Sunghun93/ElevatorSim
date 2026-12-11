"""episode_recorder — 에피소드 단위 HDF5 수집기 (T5, PLAN_data_collection.md).

Isaac 비의존(순수 h5py+numpy)으로 작성 — 호출측(run_multifloor_interactive)이 매 캡처 step 마다
관측/액션/aux 를 numpy 로 뽑아 `append()`, 에피소드 종료(`P`) 시 `save()` 가 1개 HDF5 파일로 일괄 write
한다(D4). `N` 으로 새 에피소드 시작 시 `begin()`(직전 미저장분은 `discard()`/`begin()` 으로 폐기, D3).

파일 레이아웃 (PLAN_data_collection.md §4):
    <output_dir>/<run_tag>/episode_%04d.hdf5
      attrs: contract_ver, robot_type, task_desc, joint_names, action_names,
             mobile_names, mobile_action_names, camera_names, fps,
             start_floor, target_floor, seed, episode_index, created_utc
      observations/images/<cam>            (T,H,W,3) uint8        [gzip]
      observations/images/<cam>_depth      (T,H,W)   float32      [gzip, depth=on 일 때만]
      observations/joint_pos               (T,J)     float32
      observations/joint_vel               (T,J)     float32
      observations/mobile_velocity         (T,3)     float32      [mobile 설정 시]
      actions/joint_target                 (T,J)     float32
      actions/mobile_command               (T,3)     float32      [mobile 설정 시]
      aux/{fsm_state(str), dest_floor(str), sim_step(int64)}
      aux.attrs/{goal_pose(7,), success(uint8), button_role(str), button_key(str),
                 sample_seed(int), sample_index(int),
                 spawn_parameters(3,), spawn_pose_requested(7,), spawn_pose_actual(7,),
                 left_observation_metrics(5,)}  [auto 모드; 있을 때만]

auto 모드(무인 루프)는 에피소드당 1개인 메타를 aux 그룹 **attrs** 로 남긴다(시계열 아님):
  goal_pose = 이 에피소드 press-target [x,y,z, qw,qx,qy,qz], success = 최종 성공 여부, button_role/key = 누른 버튼.
    seed는 run seed, sample_seed/sample_index는 실제 press sampler 입력/순번이다.
    spawn_parameters=[standoff,lateral,yaw_rad],
    spawn_pose_*=[x,y,z,qw,qx,qy,qz],
    left_observation_metrics=[distance_m,angle_deg,pixel_u,pixel_v,max_joint_drift_rad]이다.
    teleop 은 auto 전용 값을 안 주므로 attrs 미기록(하위호환).
"""

import math
import os
from pathlib import Path
from typing import Optional

import numpy as np


class EpisodeRecorder:
    """에피소드 프레임을 버퍼링했다가 종료 시 HDF5 1파일로 저장.

    Parameters
    ----------
    output_dir : 저장 루트(collector.yaml output_dir). 없으면 호출측이 recorder 생성 안 함.
    run_tag    : 런 식별 폴더명(`<building>_seed<seed>_<YYYYmmdd-HHMMSS>`, D5).
    joint_names: 기록 대상 joint 이름(robot.joints 순) — meta + 열 순서 기준.
    camera_names: 기록 대상 카메라 이름.
    record_depth: depth 채널 저장 여부(D6, 기본 off).
    fps        : 실제 캡처 주기(양의 정수 Hz) — meta 기록용.
    """

    def __init__(self, output_dir, run_tag: str, joint_names: list,
                 camera_names: list, record_depth: bool, fps: float,
                 *, robot_type: str, task_desc: str,
                 mobile_names=(), calibration_metadata=None):
        self.calibration_metadata = dict(calibration_metadata or {})
        self.run_dir = Path(output_dir) / run_tag
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.joint_names = list(joint_names)
        self.action_names = list(joint_names)
        self.mobile_names = list(mobile_names)
        self.mobile_action_names = list(mobile_names)
        self.camera_names = list(camera_names)
        self.record_depth = bool(record_depth)
        self.fps = float(fps)
        self.robot_type = str(robot_type).strip()
        self.task_desc = str(task_desc).strip()
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"fps 는 유한한 양수여야: {self.fps}")
        if not self.fps.is_integer():
            raise ValueError(f"fps 는 데이터 계약상 정수 Hz여야: {self.fps}")
        self.fps = int(self.fps)
        if not self.robot_type:
            raise ValueError("robot_type 은 비어 있을 수 없음")
        if not self.task_desc:
            raise ValueError("task_desc 는 비어 있을 수 없음")
        if len(self.joint_names) != len(set(self.joint_names)):
            raise ValueError(f"joint_names 중복: {self.joint_names}")
        if len(self.camera_names) != len(set(self.camera_names)):
            raise ValueError(f"camera_names 중복: {self.camera_names}")
        if len(self.mobile_names) != len(set(self.mobile_names)):
            raise ValueError(f"mobile_names 중복: {self.mobile_names}")
        if self.mobile_names and self.mobile_names != [
            "linear_x", "linear_y", "angular_z"
        ]:
            raise ValueError(
                "mobile_names는 base-frame [linear_x, linear_y, angular_z]여야: "
                f"{self.mobile_names}"
            )
        self.recording = False
        self._episode_meta = {}
        self._reset_buffers()

    # ─── 버퍼 ───

    def _reset_buffers(self):
        self._images = {name: [] for name in self.camera_names}
        self._depths = {name: [] for name in self.camera_names}
        self._joint_pos = []
        self._joint_vel = []
        self._joint_target = []
        self._mobile_velocity = []
        self._mobile_command = []
        self._fsm_state = []
        self._dest_floor = []
        self._sim_step = []

    @property
    def frame_count(self) -> int:
        return len(self._joint_pos)

    # ─── 생애주기 ───

    def begin(self, start_floor: str, target_floor: str, seed: int,
              *, goal_pose=None, button_role: Optional[str] = None,
              button_key: Optional[str] = None,
              sample_seed: Optional[int] = None,
              sample_index: Optional[int] = None,
              spawn_parameters=None,
              spawn_pose_requested=None,
              spawn_pose_actual=None,
              left_observation_metrics=None, appearance=None):
        """새 에피소드 시작 — 버퍼 비우고 기록 활성화. 직전 미저장분은 폐기된다(D3).

        auto 모드 선택 메타(에피소드당 1개, None 이면 미기록 → teleop 하위호환):
          goal_pose   : press-target [x,y,z, qw,qx,qy,qz] (길이 7). aux.attrs 로 저장.
          button_role : 누른 버튼 role(hall_up/hall_down/cabin 등).
          button_key  : 누른 버튼 key(층/식별자).
          spawn_parameters       : [standoff,lateral,yaw_rad].
          spawn_pose_requested   : 요청한 root [x,y,z,qw,qx,qy,qz].
          spawn_pose_actual      : 기록 시작 직전 live root [x,y,z,qw,qx,qy,qz].
          left_observation_metrics:
              [distance_m,angle_deg,pixel_u,pixel_v,max_joint_drift_rad]."""
        self._reset_buffers()
        self._episode_meta = {
            "start_floor": str(start_floor),
            "target_floor": str(target_floor),
            "seed": int(seed),
        }
        if appearance is not None:
            import json
            if not isinstance(appearance, dict) or appearance.get('schema_version') not in (1, 2):
                raise ValueError('appearance snapshot schema_version must be 1 or 2')
            self._episode_meta['appearance_json'] = json.dumps(appearance, sort_keys=True, allow_nan=False)
        if goal_pose is not None:
            pose_array = np.asarray(goal_pose, dtype=np.float32)
            if pose_array.shape != (7,):
                raise ValueError(f"goal_pose 는 길이 7 [x,y,z,qw,qx,qy,qz] 이어야: {pose_array.shape}")
            self._episode_meta["goal_pose"] = pose_array
        if button_role is not None:
            self._episode_meta["button_role"] = str(button_role)
        if button_key is not None:
            self._episode_meta["button_key"] = str(button_key)
        if sample_seed is not None:
            self._episode_meta["sample_seed"] = int(sample_seed)
        if sample_index is not None:
            self._episode_meta["sample_index"] = int(sample_index)
        self._store_vector_meta("spawn_parameters", spawn_parameters, 3)
        self._store_vector_meta("spawn_pose_requested", spawn_pose_requested, 7)
        self._store_vector_meta("spawn_pose_actual", spawn_pose_actual, 7)
        self._store_vector_meta(
            "left_observation_metrics", left_observation_metrics, 5
        )
        self.recording = True

    def discard(self):
        """현재 에피소드 버퍼 폐기(저장 안 함)."""
        self._reset_buffers()
        self.recording = False

    def set_left_observation_metrics(self, values):
        """home에서 시작한 녹화에 observation lock 검증값을 후행 기록한다."""
        if not self.recording:
            raise RuntimeError(
                "recording 중에만 left_observation_metrics를 갱신할 수 있습니다"
            )
        self._store_vector_meta("left_observation_metrics", values, 5)

    def append(self, *, images: dict, depths: Optional[dict],
               joint_pos, joint_vel, joint_target,
               mobile_velocity=None, mobile_command=None,
               fsm_state: str, dest_floor: Optional[str], sim_step: int):
        """한 캡처 프레임 적재. images/depths 는 {cam_name: (H,W,3)/(H,W) ndarray}.
        joint_* 는 (J,) array-like. 기록 비활성이면 무시."""
        if not self.recording:
            return
        missing_images = [name for name in self.camera_names if name not in images]
        if missing_images:
            raise ValueError(f"RGB 프레임 누락: {missing_images}")
        if self.record_depth:
            missing_depths = [
                name for name in self.camera_names
                if depths is None or name not in depths
            ]
            if missing_depths:
                raise ValueError(f"depth=true 인데 depth 프레임 누락: {missing_depths}")

        # 아래 모든 입력을 먼저 검증한 뒤 버퍼를 한 번에 갱신한다. 카메라별 검증과
        # append를 섞으면 뒤쪽 카메라/depth 실패 시 앞쪽 버퍼만 늘어나는 부분 commit이 생긴다.
        # copy=True는 Isaac Lab이 제자리 갱신하는 sensor/robot tensor의 numpy view를
        # 에피소드 버퍼에서 분리한다(그렇지 않으면 과거 프레임이 마지막 값으로 변할 수 있음).
        joint_pos = np.array(joint_pos, dtype=np.float32, copy=True)
        joint_vel = np.array(joint_vel, dtype=np.float32, copy=True)
        joint_target = np.array(joint_target, dtype=np.float32, copy=True)
        expected_shape = (len(self.joint_names),)
        for field_name, values in (
            ("joint_pos", joint_pos),
            ("joint_vel", joint_vel),
            ("joint_target", joint_target),
        ):
            if values.shape != expected_shape:
                raise ValueError(f"{field_name} shape={values.shape}, 기대={expected_shape}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{field_name}에 유한하지 않은 값이 있습니다")
        mobile_expected_shape = (len(self.mobile_names),)
        if self.mobile_names:
            if mobile_velocity is None or mobile_command is None:
                raise ValueError(
                    "mobile 저장이 활성인데 mobile_velocity/mobile_command가 누락됐습니다"
                )
            mobile_velocity = np.array(
                mobile_velocity, dtype=np.float32, copy=True
            )
            mobile_command = np.array(
                mobile_command, dtype=np.float32, copy=True
            )
            for field_name, values in (
                ("mobile_velocity", mobile_velocity),
                ("mobile_command", mobile_command),
            ):
                if values.shape != mobile_expected_shape:
                    raise ValueError(
                        f"{field_name} shape={values.shape}, 기대={mobile_expected_shape}"
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"{field_name}에 유한하지 않은 값이 있습니다")
        elif mobile_velocity is not None or mobile_command is not None:
            raise ValueError(
                "mobile_names가 비어 있는데 mobile_velocity/mobile_command가 전달됐습니다"
            )
        validated_images = {}
        validated_depths = {}
        for name in self.camera_names:
            rgb_source = np.asarray(images[name])
            if rgb_source.dtype != np.uint8:
                raise ValueError(f"{name} RGB dtype={rgb_source.dtype}, 기대=uint8")
            rgb = np.array(rgb_source, dtype=np.uint8, copy=True)
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"{name} RGB shape={rgb.shape}, 기대=(H,W,3)")
            if self._images[name] and rgb.shape != self._images[name][0].shape:
                raise ValueError(
                    f"{name} RGB 해상도 변경: {self._images[name][0].shape} → {rgb.shape}"
                )
            validated_images[name] = rgb
            if self.record_depth:
                depth = np.array(depths[name], dtype=np.float32, copy=True)
                if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
                    raise ValueError(
                        f"{name} depth shape={depth.shape}, RGB 공간 shape={rgb.shape[:2]}"
                    )
                validated_depths[name] = depth

        normalized_fsm_state = str(fsm_state)
        normalized_dest_floor = "" if dest_floor is None else str(dest_floor)
        normalized_sim_step = int(sim_step)

        for name in self.camera_names:
            self._images[name].append(validated_images[name])
            if self.record_depth:
                self._depths[name].append(validated_depths[name])
        self._joint_pos.append(joint_pos)
        self._joint_vel.append(joint_vel)
        self._joint_target.append(joint_target)
        if self.mobile_names:
            self._mobile_velocity.append(mobile_velocity)
            self._mobile_command.append(mobile_command)
        self._fsm_state.append(normalized_fsm_state)
        self._dest_floor.append(normalized_dest_floor)
        self._sim_step.append(normalized_sim_step)

    def save(self, created_utc: str, *, success: Optional[bool] = None) -> Optional[Path]:
        """버퍼를 다음 episode_%04d.hdf5 로 일괄 write(D4). 빈 에피소드면 None.
        created_utc 는 호출측이 주입(시간 API 는 Isaac 런타임에서 생성).
        success: auto 모드 최종 성공 여부(None 이면 미기록 — teleop 하위호환)."""
        import h5py

        if self.frame_count == 0:
            self.recording = False
            return None

        self._validate_buffer_lengths()
        episode_index = self._next_index()
        final_path = self.run_dir / f"episode_{episode_index:04d}.hdf5"
        path = self.run_dir / f".episode_{episode_index:04d}.hdf5.partial"
        path.unlink(missing_ok=True)
        string_dt = h5py.string_dtype(encoding="utf-8")

        with h5py.File(path, "w") as handle:
            handle.attrs["contract_ver"] = "v2"
            handle.attrs["robot_type"] = self.robot_type
            handle.attrs["task_desc"] = self.task_desc
            handle.attrs["joint_names"] = np.array(self.joint_names, dtype=string_dt)
            handle.attrs["action_names"] = np.array(self.action_names, dtype=string_dt)
            handle.attrs["mobile_names"] = np.array(
                self.mobile_names, dtype=string_dt
            )
            handle.attrs["mobile_action_names"] = np.array(
                self.mobile_action_names, dtype=string_dt
            )
            handle.attrs["camera_names"] = np.array(self.camera_names, dtype=string_dt)
            handle.attrs["fps"] = self.fps
            handle.attrs["episode_index"] = episode_index
            handle.attrs["created_utc"] = created_utc
            handle.attrs["start_floor"] = self._episode_meta.get("start_floor", "")
            handle.attrs["target_floor"] = self._episode_meta.get("target_floor", "")
            handle.attrs["seed"] = int(self._episode_meta.get("seed", 0))

            for key, value in self.calibration_metadata.items():
                handle.attrs["calibration_" + key] = value

            observations = handle.create_group("observations")
            images_group = observations.create_group("images")
            for name in self.camera_names:
                rgb = np.stack(self._images[name])             # (T,H,W,3)
                images_group.create_dataset(name, data=rgb, compression="gzip",
                                            chunks=(1,) + rgb.shape[1:])
                if self.record_depth and self._depths[name]:
                    depth = np.stack(self._depths[name])       # (T,H,W)
                    images_group.create_dataset(f"{name}_depth", data=depth,
                                                compression="gzip",
                                                chunks=(1,) + depth.shape[1:])
            observations.create_dataset("joint_pos", data=np.stack(self._joint_pos))
            observations.create_dataset("joint_vel", data=np.stack(self._joint_vel))
            if self.mobile_names:
                observations.create_dataset(
                    "mobile_velocity", data=np.stack(self._mobile_velocity)
                )

            actions = handle.create_group("actions")
            actions.create_dataset("joint_target", data=np.stack(self._joint_target))
            if self.mobile_names:
                actions.create_dataset(
                    "mobile_command", data=np.stack(self._mobile_command)
                )

            aux = handle.create_group("aux")
            if 'appearance_json' in self._episode_meta:
                aux.create_group('appearance').create_dataset(
                    'snapshot', data=self._episode_meta['appearance_json'], dtype=string_dt)
            aux.create_dataset("fsm_state", data=np.array(self._fsm_state, dtype=string_dt))
            aux.create_dataset("dest_floor", data=np.array(self._dest_floor, dtype=string_dt))
            aux.create_dataset("sim_step", data=np.asarray(self._sim_step, dtype=np.int64))
            # auto 모드 에피소드-레벨 메타(있을 때만; 시계열 아니라 attrs).
            if "goal_pose" in self._episode_meta:
                aux.attrs["goal_pose"] = self._episode_meta["goal_pose"]
            if "button_role" in self._episode_meta:
                aux.attrs["button_role"] = self._episode_meta["button_role"]
            if "button_key" in self._episode_meta:
                aux.attrs["button_key"] = self._episode_meta["button_key"]
            if "sample_seed" in self._episode_meta:
                aux.attrs["sample_seed"] = self._episode_meta["sample_seed"]
            if "sample_index" in self._episode_meta:
                aux.attrs["sample_index"] = self._episode_meta["sample_index"]
            for key in (
                "spawn_parameters",
                "spawn_pose_requested",
                "spawn_pose_actual",
                "left_observation_metrics",
            ):
                if key in self._episode_meta:
                    aux.attrs[key] = self._episode_meta[key]
            if success is not None:
                aux.attrs["success"] = np.uint8(1 if success else 0)

        os.replace(path, final_path)
        self._reset_buffers()
        self.recording = False
        return final_path

    # ─── 내부 ───

    def _store_vector_meta(self, key, values, expected_length):
        """선택 episode vector metadata를 finite float32로 정규화해 보관한다."""
        if values is None:
            return
        vector = np.asarray(values, dtype=np.float32)
        expected_shape = (expected_length,)
        if vector.shape != expected_shape:
            raise ValueError(
                f"{key} 는 shape={expected_shape} 이어야: {vector.shape}"
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{key}에 유한하지 않은 값이 있습니다")
        self._episode_meta[key] = vector

    def _validate_buffer_lengths(self):
        """저장 전 모든 시계열 길이가 joint_pos 기준 frame_count와 같은지 확인."""
        expected = self.frame_count
        lengths = {
            "observations/joint_vel": len(self._joint_vel),
            "actions/joint_target": len(self._joint_target),
            "aux/fsm_state": len(self._fsm_state),
            "aux/dest_floor": len(self._dest_floor),
            "aux/sim_step": len(self._sim_step),
        }
        if self.mobile_names:
            lengths["observations/mobile_velocity"] = len(self._mobile_velocity)
            lengths["actions/mobile_command"] = len(self._mobile_command)
        for name in self.camera_names:
            lengths[f"observations/images/{name}"] = len(self._images[name])
            if self.record_depth:
                lengths[f"observations/images/{name}_depth"] = len(self._depths[name])
        mismatched = {
            field_name: length
            for field_name, length in lengths.items()
            if length != expected
        }
        if mismatched:
            raise ValueError(
                f"에피소드 버퍼 길이 불일치(joint_pos={expected}): {mismatched}"
            )

    def _next_index(self) -> int:
        """run_dir 내 episode_%04d.hdf5 스캔 → 다음 인덱스(기존과 충돌 없이 증번)."""
        existing = sorted(self.run_dir.glob("episode_*.hdf5"))
        max_index = -1
        for path in existing:
            stem = path.stem.split("_")[-1]
            if stem.isdigit():
                max_index = max(max_index, int(stem))
        return max_index + 1
