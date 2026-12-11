#!/usr/bin/env python3
"""Atomic Isaac commands → Cyclo MoveL/head trajectory plus bimanual home.

auto 수집에서 Isaac은 Cyclo의 MoveL 타입서포트를 갖지 않으므로, 명령 발행은 Cyclo 쪽
ROS2 환경(ai_worker 컨테이너)에서 도는 이 relay가 담당한다. 오른팔과 head는
``session/request/phase-or-kind/target/duration``이 결합된
``std_msgs/Float64MultiArray`` 한 건으로 받는다. target과 request가 다른 topic에서
재정렬되는 경로는 존재하지 않는다. home은 collector.yaml의 명시적 양팔 14축을
기존 Int32 request로 받아 단일 JointTrajectory로 발행한다.

설계:
- **right pose = atomic base-frame payload**: relay callback이 받은 그 pose로만 MoveL을 만든다.
- **session latch + exact dedupe**: valid first session만 받고, byte-identical duplicate는
  명령 재발행 없이 status만 다시 보낸다. 같은 id/다른 payload는 collision으로 거부한다.
- **dispatch ACK**: downstream publish 호출 뒤 command CRC를 포함한 status를 보낸다.
  이는 controller 수렴 ACK가 아니며 collector가 live state로 별도 판정한다.
- **home = joint-space**: home 신호는 stale TF와 무관하게 양팔 14축을 한 메시지로 발행한다.

단일출처 = collector.yaml auto.motion(전체 config_loader 는 scene_assembler 의존이라 import 안 하고
yaml 만 경량 파싱). 개별 필드는 ROS param override 허용(-p goal_frame:=... 등).

WHERE THIS RUNS: ai_worker 컨테이너(robotis/ai-worker) — cyclo movel 과 동일 zenoh graph(domain 30).
  robotis_interfaces·tf2_ros·rclpy 가 그 컨테이너에 있다(Isaac 번들엔 없음 — ABI 분리).

Run:
    python3 ee_target_to_movel_relay.py --ros-args \
        -p config_path:=/workspace/frontier_simulation/script/isaac_sim/data/collector/collector.yaml \
        -p use_sim_time:=true
"""

import math
from pathlib import Path
import secrets
import sys
import time

import yaml

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

import tf2_ros
from std_msgs.msg import Float64MultiArray, Int32
from std_srvs.srv import SetBool
from robotis_interfaces.msg import MoveL
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

_UTILS_DIR = Path(__file__).resolve().parents[1] / "utils"
if str(_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(_UTILS_DIR))
import command_envelope as envelope  # noqa: E402

_DEFAULT_CONFIG = "/workspace/frontier_simulation/script/isaac_sim/data/collector/collector.yaml"


class EeTargetToMoveLRelay(Node):
    """Atomic right/head commands plus existing home/left request paths."""

    def __init__(self):
        super().__init__("ee_target_to_movel_relay")

        config_path = self.declare_parameter(
            "config_path", _DEFAULT_CONFIG).get_parameter_value().string_value
        with open(config_path) as config_file:
            auto_config = (yaml.safe_load(config_file) or {}).get("auto", {})
        motion = auto_config.get("motion")
        left_observation = auto_config.get("left_observation") or {}
        head_observation = auto_config.get("head_observation") or {}
        if not motion:
            raise RuntimeError(f"{config_path}: auto.motion 블록 없음 — MoveL relay 설정 불가")
        motion_legacy = sorted({
            "approach_signal_topic",
            "press_signal_topic",
        }.intersection(motion))
        if motion_legacy:
            raise ValueError(
                f"legacy right split topic은 atomic relay와 병용 불가: "
                f"{motion_legacy}"
            )
        head_legacy = sorted({
            "joint_value_topics",
            "signal_topic",
        }.intersection(head_observation))
        if head_legacy:
            raise ValueError(
                f"legacy head split topic은 atomic relay와 병용 불가: "
                f"{head_legacy}"
            )

        # 개별 필드 = collector.yaml 기본 + ROS param override 허용.
        def motion_param(key, default=None):
            value = motion.get(key, default)
            return self.declare_parameter(key, value).value

        self.goal_frame = str(motion_param("goal_frame")).strip()
        self.movel_topic = str(motion_param("movel_topic")).strip()
        self.command_protocol = str(
            motion_param("command_protocol", envelope.PROTOCOL_MODE)
        ).strip()
        self.right_command_topic = str(
            motion_param("right_command_topic", "/movel/right/command")
        ).strip()
        self.right_status_topic = str(
            motion_param("right_status_topic", "/movel/right/status")
        ).strip()
        self.home_signal_topic = str(
            motion_param("home_signal_topic", "/movel/go_home")
        ).strip()
        self.home_duration_sec = float(
            motion_param("home_duration_sec", 3.0)
        )
        self.home_joint_goal_topic = str(
            motion_param(
                "home_joint_goal_topic",
                "/ai_worker_movel_controller/bimanual_joint_goal",
            )
        ).strip()
        home_joint_names = motion.get("home_joint_names")
        home_joint_positions = motion.get("home_joint_positions")
        if not isinstance(home_joint_names, list):
            raise ValueError("auto.motion.home_joint_names는 목록이어야 합니다")
        if not isinstance(home_joint_positions, list):
            raise ValueError("auto.motion.home_joint_positions는 목록이어야 합니다")
        self.home_joint_names = [
            str(joint_name).strip() for joint_name in home_joint_names
        ]
        try:
            self.home_joint_positions = [
                float(position) for position in home_joint_positions
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(
                "auto.motion.home_joint_positions는 숫자 목록이어야 합니다"
            ) from error
        self._validate_home_joint_contract()
        named_topics = {
            "goal_frame": self.goal_frame,
            "movel_topic": self.movel_topic,
            "right_command_topic": self.right_command_topic,
            "right_status_topic": self.right_status_topic,
            "home_signal_topic": self.home_signal_topic,
            "home_joint_goal_topic": self.home_joint_goal_topic,
        }
        empty_names = [name for name, value in named_topics.items() if not value.strip()]
        if empty_names:
            raise ValueError(f"비어 있는 frame/topic 설정: {empty_names}")
        topic_values = list(named_topics.values())
        if len(topic_values) != len(set(topic_values)):
            raise ValueError(
                f"right command/status/home/출력 토픽은 서로 달라야 합니다: "
                f"{topic_values}"
            )
        if self.command_protocol != envelope.PROTOCOL_MODE:
            raise ValueError(
                "command_protocol 불일치: "
                f"{self.command_protocol!r}/{envelope.PROTOCOL_MODE!r}"
            )
        if (
            not math.isfinite(self.home_duration_sec)
            or self.home_duration_sec <= 0.0
        ):
            raise ValueError(
                f"home_duration_sec는 유한한 양수여야: {self.home_duration_sec}"
            )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.movel_publisher = self.create_publisher(MoveL, self.movel_topic, 10)
        self.home_joint_publisher = self.create_publisher(
            JointTrajectory, self.home_joint_goal_topic, 10
        )
        self.atomic_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.relay_instance_id = secrets.randbits(32) or 1
        self.atomic_ledger = envelope.AtomicRequestLedger()
        self._last_status_ns = {}
        self.right_status_publisher = self.create_publisher(
            Float64MultiArray, self.right_status_topic, self.atomic_qos
        )
        self.right_command_subscription = self.create_subscription(
            Float64MultiArray,
            self.right_command_topic,
            self._on_right_command,
            self.atomic_qos,
        )
        self.home_signal_subscription = self.create_subscription(
            Int32, self.home_signal_topic, self._on_home_signal, 10
        )
        self.last_home_request_id = 0

        self.published_count = 0
        left_enabled = left_observation.get("enabled", False)
        if type(left_enabled) is not bool:
            raise ValueError(
                "auto.left_observation.enabled는 YAML boolean이어야: "
                f"{left_enabled!r}"
            )
        self.left_enabled = left_enabled
        self.pending_left_align_id = None
        self.pending_left_lock_id = None
        self._last_warning_ns = {}
        if self.left_enabled:
            self._configure_left_observation(left_observation)
        head_enabled = head_observation.get("enabled", False)
        if type(head_enabled) is not bool:
            raise ValueError(
                "auto.head_observation.enabled는 YAML boolean이어야: "
                f"{head_enabled!r}"
            )
        self.head_enabled = head_enabled
        if self.head_enabled:
            self._configure_head_observation(head_observation)
        self.get_logger().info(
            f"atomic right relay up: {self.right_command_topic} "
            f"-> MoveL={self.movel_topic}, status={self.right_status_topic}; "
            f"home={self.home_signal_topic}->{self.home_joint_goal_topic}; "
            f"relay_instance={self.relay_instance_id}"
        )

    def _validate_home_joint_contract(self):
        """Validate the relay-side copy of the exact FFW bimanual-home contract."""
        if len(self.home_joint_names) != 14:
            raise ValueError(
                "auto.motion.home_joint_names는 양팔 14축이어야 합니다: "
                f"{len(self.home_joint_names)}"
            )
        if len(self.home_joint_positions) != len(self.home_joint_names):
            raise ValueError(
                "auto.motion home joint 이름/위치 길이가 다릅니다: "
                f"{len(self.home_joint_names)}/{len(self.home_joint_positions)}"
            )
        if any(not joint_name for joint_name in self.home_joint_names):
            raise ValueError("auto.motion.home_joint_names에 빈 이름이 있습니다")
        if len(set(self.home_joint_names)) != len(self.home_joint_names):
            raise ValueError("auto.motion.home_joint_names에 중복이 있습니다")
        expected_names = {
            f"arm_{side}_joint{index}"
            for side in ("l", "r")
            for index in range(1, 8)
        }
        if set(self.home_joint_names) != expected_names:
            missing = sorted(expected_names - set(self.home_joint_names))
            extra = sorted(set(self.home_joint_names) - expected_names)
            raise ValueError(
                "auto.motion.home_joint_names가 FFW 양팔 14축과 다릅니다: "
                f"missing={missing} extra={extra}"
            )
        if not all(math.isfinite(value) for value in self.home_joint_positions):
            raise ValueError(
                "auto.motion.home_joint_positions는 모두 유한해야 합니다"
            )

    def _configure_left_observation(self, config):
        """왼팔 unlock→MoveL→lock 중계 채널과 ack publisher를 구성한다."""
        def left_param(key, default=None):
            value = config.get(key, default)
            return self.declare_parameter(f"left_observation.{key}", value).value

        self.left_target_frame = str(
            left_param("ee_target_frame", "left_observation_target")
        ).strip()
        self.left_movel_topic = str(
            left_param("movel_topic", "/l_goal_move")
        ).strip()
        self.left_align_signal_topic = str(
            left_param("align_signal_topic", "/movel/left_observation_align")
        ).strip()
        self.left_lock_signal_topic = str(
            left_param("lock_signal_topic", "/movel/left_observation_lock")
        ).strip()
        self.left_align_status_topic = str(
            left_param(
                "align_status_topic", "/movel/left_observation_align_status"
            )
        ).strip()
        self.left_lock_status_topic = str(
            left_param(
                "lock_status_topic", "/movel/left_observation_lock_status"
            )
        ).strip()
        self.left_lock_service = str(
            left_param(
                "lock_service",
                "/ai_worker_movel_controller/set_left_arm_lock",
            )
        ).strip()
        self.left_duration_sec = float(left_param("duration_sec", 2.5))
        self.left_max_target_age = float(left_param("max_target_age", 0.5))

        names = {
            "ee_target_frame": self.left_target_frame,
            "movel_topic": self.left_movel_topic,
            "align_signal_topic": self.left_align_signal_topic,
            "lock_signal_topic": self.left_lock_signal_topic,
            "align_status_topic": self.left_align_status_topic,
            "lock_status_topic": self.left_lock_status_topic,
            "lock_service": self.left_lock_service,
        }
        empty_names = [name for name, value in names.items() if not value]
        if empty_names:
            raise ValueError(f"비어 있는 left_observation frame/topic: {empty_names}")
        left_topics = [
            self.left_movel_topic,
            self.left_align_signal_topic,
            self.left_lock_signal_topic,
            self.left_align_status_topic,
            self.left_lock_status_topic,
        ]
        all_topics = (
            [
                self.movel_topic,
                self.right_command_topic,
                self.right_status_topic,
                self.home_signal_topic,
                self.home_joint_goal_topic,
            ]
            + left_topics
        )
        if len(set(all_topics)) != len(all_topics):
            raise ValueError(
                "right motion/left observation topic은 서로 달라야 합니다: "
                f"{all_topics}"
            )
        if not math.isfinite(self.left_duration_sec) or self.left_duration_sec <= 0.0:
            raise ValueError(
                f"left_observation.duration_sec는 유한한 양수여야: {self.left_duration_sec}"
            )
        if not math.isfinite(self.left_max_target_age) or self.left_max_target_age <= 0.0:
            raise ValueError(
                "left_observation.max_target_age는 유한한 양수여야: "
                f"{self.left_max_target_age}"
            )

        self.left_movel_publisher = self.create_publisher(
            MoveL, self.left_movel_topic, 10
        )
        self.left_align_status_publisher = self.create_publisher(
            Int32, self.left_align_status_topic, 10
        )
        self.left_lock_status_publisher = self.create_publisher(
            Int32, self.left_lock_status_topic, 10
        )
        self.left_lock_client = self.create_client(SetBool, self.left_lock_service)
        self.left_align_subscription = self.create_subscription(
            Int32, self.left_align_signal_topic, self._on_left_align_signal, 10
        )
        self.left_lock_subscription = self.create_subscription(
            Int32, self.left_lock_signal_topic, self._on_left_lock_signal, 10
        )
        self.last_left_align_id = 0
        self.last_left_lock_id = 0
        self.get_logger().info(
            "left observation relay up: "
            f"TF({self.goal_frame}→{self.left_target_frame}) "
            f"unlock({self.left_lock_service})→{self.left_movel_topic}→lock"
        )

    def _configure_head_observation(self, config):
        """Atomic Isaac command -> standard two-joint head trajectory."""
        def head_param(key, default=None):
            value = config.get(key, default)
            return self.declare_parameter(f"head_observation.{key}", value).value

        self.head_joint_names = [
            str(value).strip()
            for value in head_param(
                "joint_names", ["head_joint1", "head_joint2"]
            )
        ]
        self.head_command_topic = str(
            head_param("command_topic", "/movel/head_observation/command")
        ).strip()
        self.head_status_topic = str(
            head_param("status_topic", "/movel/head_observation/status")
        ).strip()
        self.head_trajectory_topic = str(
            head_param(
                "trajectory_topic",
                "/leader/joystick_controller_left/joint_trajectory",
            )
        ).strip()
        raw_limits = config.get(
            "joint_limits", [[-0.2317, 0.6951], [-0.35, 0.35]]
        )
        try:
            self.head_joint_limits = [
                (float(limit[0]), float(limit[1])) for limit in raw_limits
            ]
        except (TypeError, ValueError, IndexError) as error:
            raise ValueError(
                "auto.head_observation.joint_limits는 2축 [low,high]여야"
            ) from error
        if self.head_joint_names != ["head_joint1", "head_joint2"]:
            raise ValueError(
                "auto.head_observation.joint_names 순서가 잘못됐습니다: "
                f"{self.head_joint_names}"
            )
        if len(self.head_joint_limits) != 2 or any(
            not math.isfinite(low)
            or not math.isfinite(high)
            or high <= low
            for low, high in self.head_joint_limits
        ):
            raise ValueError(
                f"head joint limits가 잘못됐습니다: {self.head_joint_limits}"
            )
        head_topics = (
            self.head_command_topic,
            self.head_status_topic,
            self.head_trajectory_topic,
        )
        if any(not topic for topic in head_topics):
            raise ValueError("head observation topic은 비어 있을 수 없습니다")
        if len(head_topics) != len(set(head_topics)):
            raise ValueError(f"head observation topic 중복: {head_topics}")
        cross_topics = [
            self.movel_topic,
            self.right_command_topic,
            self.right_status_topic,
            self.home_signal_topic,
            self.home_joint_goal_topic,
            *head_topics,
        ]
        if self.left_enabled:
            cross_topics.extend([
                self.left_movel_topic,
                self.left_align_signal_topic,
                self.left_lock_signal_topic,
                self.left_align_status_topic,
                self.left_lock_status_topic,
            ])
        if len(cross_topics) != len(set(cross_topics)):
            raise ValueError(
                "right/head/left command·status 토픽은 서로 달라야 합니다: "
                f"{cross_topics}"
            )

        self.head_trajectory_publisher = self.create_publisher(
            JointTrajectory, self.head_trajectory_topic, 10
        )
        self.head_status_publisher = self.create_publisher(
            Float64MultiArray, self.head_status_topic, self.atomic_qos
        )
        self.head_command_subscription = self.create_subscription(
            Float64MultiArray,
            self.head_command_topic,
            self._on_head_command,
            self.atomic_qos,
        )
        self.get_logger().info(
            "head observation relay up: "
            f"{self.head_command_topic} -> {self.head_trajectory_topic}, "
            f"status={self.head_status_topic}"
        )

    def _on_head_command(self, msg):
        values = tuple(float(value) for value in msg.data)
        if not values or envelope.is_idle_envelope(
            values, envelope.HEAD_ENVELOPE_SIZE
        ):
            return
        try:
            command = envelope.decode_head_command(values)
        except ValueError as error:
            self._warn_throttled(
                "head_atomic_payload",
                f"head atomic command 거부: {error}",
            )
            return
        if not self._single_atomic_route(
            "head",
            self.head_command_topic,
            self.head_status_topic,
            self.head_trajectory_topic,
            command,
        ):
            return
        disposition = self.atomic_ledger.classify(
            "head",
            command.session_id,
            command.request_id,
            command.values,
        )
        if self._handle_non_new_atomic(
            "head", command, disposition, self.head_status_publisher
        ):
            return
        for index, value in enumerate(command.joint_positions):
            low, high = self.head_joint_limits[index]
            if not low <= value <= high:
                self._publish_atomic_status(
                    self.head_status_publisher,
                    command,
                    envelope.STATUS_REJECTED_PAYLOAD,
                    stream="head",
                )
                self.get_logger().error(
                    f"[head s={command.session_id} id={command.request_id} "
                    f"crc={command.crc32:08x}] "
                    f"{self.head_joint_names[index]}={value:.6f} "
                    f"limit=[{low:.6f},{high:.6f}] 밖 — 발행 거부"
                )
                return
        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.head_joint_names)
        point = JointTrajectoryPoint()
        point.positions = list(command.joint_positions)
        point.time_from_start = Duration(
            seconds=command.duration_sec
        ).to_msg()
        trajectory.points = [point]
        self.head_trajectory_publisher.publish(trajectory)
        self.atomic_ledger.commit(
            "head",
            command.session_id,
            command.request_id,
            command.values,
        )
        self._publish_atomic_status(
            self.head_status_publisher,
            command,
            envelope.STATUS_DISPATCHED,
            stream="head",
            force=True,
        )
        self.get_logger().info(
            f"[head/{command.kind} s={command.session_id} "
            f"id={command.request_id} crc={command.crc32:08x}] "
            f"JointTrajectory -> {self.head_trajectory_topic} positions="
            f"{tuple(round(value, 6) for value in command.joint_positions)} "
            f"dur={command.duration_sec:.3f}s"
        )

    def _on_right_command(self, msg):
        values = tuple(float(value) for value in msg.data)
        if not values or envelope.is_idle_envelope(
            values, envelope.RIGHT_ENVELOPE_SIZE
        ):
            return
        try:
            command = envelope.decode_right_command(values)
        except ValueError as error:
            self._warn_throttled(
                "right_atomic_payload",
                f"right atomic command 거부: {error}",
            )
            return
        if not self._single_atomic_route(
            "right",
            self.right_command_topic,
            self.right_status_topic,
            self.movel_topic,
            command,
        ):
            return
        disposition = self.atomic_ledger.classify(
            "right",
            command.session_id,
            command.request_id,
            command.values,
        )
        if self._handle_non_new_atomic(
            "right", command, disposition, self.right_status_publisher
        ):
            return

        movel = MoveL()
        movel.pose.header.stamp = self.get_clock().now().to_msg()
        movel.pose.header.frame_id = self.goal_frame
        position = command.position_base_xyz
        quaternion = command.quaternion_base_wxyz
        movel.pose.pose.position.x = position[0]
        movel.pose.pose.position.y = position[1]
        movel.pose.pose.position.z = position[2]
        movel.pose.pose.orientation.w = quaternion[0]
        movel.pose.pose.orientation.x = quaternion[1]
        movel.pose.pose.orientation.y = quaternion[2]
        movel.pose.pose.orientation.z = quaternion[3]
        movel.time_from_start = Duration(
            seconds=command.duration_sec
        ).to_msg()
        self.movel_publisher.publish(movel)
        self.atomic_ledger.commit(
            "right",
            command.session_id,
            command.request_id,
            command.values,
        )
        self._publish_atomic_status(
            self.right_status_publisher,
            command,
            envelope.STATUS_DISPATCHED,
            stream="right",
            force=True,
        )
        self.published_count += 1
        self.get_logger().info(
            f"[right/{command.phase} s={command.session_id} "
            f"id={command.request_id} crc={command.crc32:08x}] "
            f"MoveL -> {self.movel_topic} "
            f"pos=({position[0]:.6f},{position[1]:.6f},{position[2]:.6f}) "
            f"quat_wxyz={tuple(round(value, 7) for value in quaternion)} "
            f"dur={command.duration_sec:.3f}s "
            f"(총 {self.published_count})"
        )

    def _single_atomic_route(
        self,
        stream,
        command_topic,
        status_topic,
        downstream_topic,
        command,
    ):
        """Reject duplicate collectors, relays, or actuator command owners."""
        publisher_counts = {
            "command": self.count_publishers(command_topic),
            "status": self.count_publishers(status_topic),
            "downstream": self.count_publishers(downstream_topic),
        }
        if all(count <= 1 for count in publisher_counts.values()):
            return True
        status_publisher = (
            self.right_status_publisher
            if stream == "right"
            else self.head_status_publisher
        )
        self._publish_atomic_status(
            status_publisher,
            command,
            envelope.STATUS_REJECTED_MULTIPLE_PUBLISHERS,
            stream=stream,
        )
        self._warn_throttled(
            f"{stream}_multiple_publishers",
            f"[{stream} s={command.session_id} id={command.request_id}] "
            f"publisher count={publisher_counts} topics="
            f"({command_topic},{status_topic},{downstream_topic}) "
            "— 명령 발행 거부",
        )
        return False

    def _handle_non_new_atomic(
        self, stream, command, disposition, status_publisher
    ):
        if disposition == envelope.DISPOSITION_NEW:
            return False
        if disposition == envelope.DISPOSITION_DUPLICATE:
            self._publish_atomic_status(
                status_publisher,
                command,
                envelope.STATUS_DUPLICATE_REACK,
                stream=stream,
            )
            return True
        status_by_disposition = {
            envelope.DISPOSITION_OLD: envelope.STATUS_REJECTED_OLD,
            envelope.DISPOSITION_SESSION_MISMATCH:
                envelope.STATUS_REJECTED_SESSION,
            envelope.DISPOSITION_ID_COLLISION:
                envelope.STATUS_REJECTED_ID_COLLISION,
        }
        status_code = status_by_disposition[disposition]
        self._publish_atomic_status(
            status_publisher,
            command,
            status_code,
            stream=stream,
        )
        self._warn_throttled(
            f"{stream}_{disposition}_{command.request_id}",
            f"[{stream} s={command.session_id} id={command.request_id} "
            f"crc={command.crc32:08x}] atomic request 거부: {disposition}; "
            f"latched_session={self.atomic_ledger.session_id}",
        )
        return True

    def _publish_atomic_status(
        self,
        publisher,
        command,
        status_code,
        *,
        stream,
        force=False,
    ):
        now_ns = time.monotonic_ns()
        key = (
            stream,
            command.session_id,
            command.request_id,
            command.crc32,
            status_code,
        )
        last_ns = self._last_status_ns.get(key, 0)
        if not force and now_ns - last_ns < int(0.1 * 1e9):
            return
        self._last_status_ns[key] = now_ns
        values = envelope.encode_dispatch_status(
            session_id=command.session_id,
            request_id=command.request_id,
            command_code=(
                command.phase_code
                if isinstance(command, envelope.RightCommand)
                else command.kind_code
            ),
            status_code=status_code,
            payload_crc=command.crc32,
            relay_instance_id=self.relay_instance_id,
        )
        message = Float64MultiArray()
        message.data = list(values)
        publisher.publish(message)

    def _warn_throttled(self, key, message, period_sec=2.0):
        now_ns = time.monotonic_ns()
        last_ns = self._last_warning_ns.get(key, 0)
        if now_ns - last_ns >= int(period_sec * 1e9):
            self._last_warning_ns[key] = now_ns
            self.get_logger().warn(message)

    @staticmethod
    def _publish_request_status(publisher, request_id):
        status = Int32()
        status.data = int(request_id)
        publisher.publish(status)

    def _lookup_fresh_transform(self, target_frame, max_age, label, request_id):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.goal_frame, target_frame, Time()
            )
        except tf2_ros.TransformException as lookup_error:
            self._warn_throttled(
                f"{label}_tf",
                f"[{label}#{request_id}] TF lookup 실패"
                f"({self.goal_frame}→{target_frame}): {lookup_error}",
            )
            return None

        stamp = transform.header.stamp
        if stamp.sec or stamp.nanosec:
            age_sec = (
                self.get_clock().now() - Time.from_msg(stamp)
            ).nanoseconds * 1e-9
            if age_sec > max_age:
                self._warn_throttled(
                    f"{label}_stale",
                    f"[{label}#{request_id}] target TF stale"
                    f"(age={age_sec:.2f}s > {max_age}s)",
                )
                return None
        return transform

    def _on_left_align_signal(self, msg):
        request_id = int(msg.data)
        if request_id <= 0:
            return
        if request_id == self.last_left_align_id:
            self._publish_request_status(
                self.left_align_status_publisher, request_id
            )
            return
        if request_id < self.last_left_align_id:
            return
        if (
            self.pending_left_align_id is not None
            or self.pending_left_lock_id is not None
        ):
            return
        if not self.left_lock_client.service_is_ready():
            self._warn_throttled(
                "left_unlock_service",
                f"[left_align#{request_id}] lock service 대기: "
                f"{self.left_lock_service}",
            )
            return

        self.pending_left_align_id = request_id
        request = SetBool.Request()
        request.data = False
        future = self.left_lock_client.call_async(request)
        future.add_done_callback(
            lambda completed, bound_id=request_id: self._complete_left_align(
                bound_id, completed
            )
        )

    def _complete_left_align(self, request_id, future):
        try:
            response = future.result()
        except Exception as service_error:  # noqa: BLE001
            self._warn_throttled(
                "left_unlock_call",
                f"[left_align#{request_id}] unlock service 예외: {service_error}",
            )
            self.pending_left_align_id = None
            return
        if response is None or not response.success:
            message = "no response" if response is None else response.message
            self._warn_throttled(
                "left_unlock_rejected",
                f"[left_align#{request_id}] unlock 거부: {message}",
            )
            self.pending_left_align_id = None
            return

        transform = self._lookup_fresh_transform(
            self.left_target_frame,
            self.left_max_target_age,
            "left_align",
            request_id,
        )
        if transform is None:
            self.pending_left_align_id = None
            return

        movel = self._move_l_from_transform(transform, self.left_duration_sec)
        self.left_movel_publisher.publish(movel)
        self.last_left_align_id = request_id
        self.pending_left_align_id = None
        self._publish_request_status(
            self.left_align_status_publisher, request_id
        )
        translation = transform.transform.translation
        self.get_logger().info(
            f"[left_align#{request_id}] unlock→MoveL → {self.left_movel_topic} "
            f"pos=({translation.x:.3f},{translation.y:.3f},{translation.z:.3f}) "
            f"dur={self.left_duration_sec:.1f}s"
        )

    def _on_left_lock_signal(self, msg):
        request_id = int(msg.data)
        if request_id <= 0:
            return
        if request_id == self.last_left_lock_id:
            self._publish_request_status(
                self.left_lock_status_publisher, request_id
            )
            return
        if request_id < self.last_left_lock_id:
            return
        if (
            self.pending_left_lock_id is not None
            or self.pending_left_align_id is not None
        ):
            return
        if not self.left_lock_client.service_is_ready():
            self._warn_throttled(
                "left_lock_service",
                f"[left_lock#{request_id}] lock service 대기: "
                f"{self.left_lock_service}",
            )
            return

        self.pending_left_lock_id = request_id
        request = SetBool.Request()
        request.data = True
        future = self.left_lock_client.call_async(request)
        future.add_done_callback(
            lambda completed, bound_id=request_id: self._complete_left_lock(
                bound_id, completed
            )
        )

    def _complete_left_lock(self, request_id, future):
        try:
            response = future.result()
        except Exception as service_error:  # noqa: BLE001
            self._warn_throttled(
                "left_lock_call",
                f"[left_lock#{request_id}] lock service 예외: {service_error}",
            )
            self.pending_left_lock_id = None
            return
        if response is None or not response.success:
            message = "no response" if response is None else response.message
            self._warn_throttled(
                "left_lock_rejected",
                f"[left_lock#{request_id}] lock 거부: {message}",
            )
            self.pending_left_lock_id = None
            return

        self.last_left_lock_id = request_id
        self.pending_left_lock_id = None
        self._publish_request_status(
            self.left_lock_status_publisher, request_id
        )
        self.get_logger().info(
            f"[left_lock#{request_id}] measured pose에서 왼팔 잠금 완료"
        )

    def _move_l_from_transform(self, transform, duration_sec):
        movel = MoveL()
        movel.pose.header.stamp = transform.header.stamp
        movel.pose.header.frame_id = self.goal_frame
        movel.pose.pose.position.x = transform.transform.translation.x
        movel.pose.pose.position.y = transform.transform.translation.y
        movel.pose.pose.position.z = transform.transform.translation.z
        movel.pose.pose.orientation = transform.transform.rotation
        movel.time_from_start = Duration(seconds=duration_sec).to_msg()
        return movel

    def _on_home_signal(self, msg: Int32):
        request_id = int(msg.data)
        if request_id <= self.last_home_request_id:
            return
        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.home_joint_names)
        point = JointTrajectoryPoint()
        point.positions = list(self.home_joint_positions)
        point.time_from_start = Duration(
            seconds=self.home_duration_sec
        ).to_msg()
        trajectory.points = [point]
        self.home_joint_publisher.publish(trajectory)
        self.last_home_request_id = request_id
        self.published_count += 1
        self.get_logger().info(
            f"[home#{request_id}] bimanual MoveJ -> "
            f"{self.home_joint_goal_topic} joints={len(trajectory.joint_names)} "
            f"dur={self.home_duration_sec:.1f}s "
            f"(총 {self.published_count})"
        )


def main():
    rclpy.init()
    relay_node = EeTargetToMoveLRelay()
    try:
        rclpy.spin(relay_node)
    except KeyboardInterrupt:
        pass
    except Exception:  # noqa: BLE001 - ROS context can close before executor wake-up
        if rclpy.ok():
            raise
    finally:
        relay_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
