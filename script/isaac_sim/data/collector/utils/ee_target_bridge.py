"""OmniGraph ROS2 bridges for collector auto mode.

Right Cartesian and head commands use one ``Float64MultiArray`` per request:
session, request id, phase/kind, complete target, and duration travel in the
same ROS callback.  The external relay returns an atomic dispatch status array.
The old TF remains diagnostic only; bimanual joint home and left observation
keep their already verified request/ack paths.

⚠️ AppLauncher 기동 후에만 import(omni/pxr/isaacsim 의존). teleop `build_ros2_arm_bridge` 와 동일 패턴.
⚠️ Isaac 5.1 `isaacsim.ros2.bridge` 노드명/attr 은 **버전민감**(generic ROS2Publisher·
   PublishTransformTree 의 message 지정·data attr). 현 컨테이너 e2e 로 확정됨 — Isaac 버전 업 시 재확인.
"""

import omni.graph.core as og
from pxr import Gf, UsdGeom

import command_envelope as envelope

EE_TARGET_PRIM = "/World/ee_target"          # 기본 ee_target Xform prim 경로(world pose 를 여기 쓴다)
EE_TARGET_GRAPH = "/World/EETargetBridge"    # OmniGraph 경로
LEFT_TARGET_PRIM = "/World/left_observation_target"
LEFT_TARGET_GRAPH = "/World/LeftObservationBridge"
HEAD_TARGET_GRAPH = "/World/HeadObservationBridge"
SIM_STATE_GRAPH = "/World/SimStateBridge"    # /clock + /joint_states 발행 그래프


# ─────────────────────────── ee_target Xform prim ───────────────────────────

def ensure_ee_target_prim(stage, prim_path: str = EE_TARGET_PRIM):
    """ee_target Xform prim 보장 — translate+orient op 를 (그 순서로) 1회 생성. 멱등.

    op 순서를 여기서 고정(translate→orient)해 두고 `set_ee_target_pose` 는 값만 쓴다
    (순서가 뒤바뀌면 회전·평행이동 합성이 틀어짐)."""
    xform = UsdGeom.Xform.Define(stage, prim_path)         # 이미 있으면 그대로 반환
    xformable = UsdGeom.Xformable(xform)
    present = {op.GetOpType() for op in xformable.GetOrderedXformOps()}
    if (UsdGeom.XformOp.TypeTranslate not in present
            or UsdGeom.XformOp.TypeOrient not in present):
        xformable.ClearXformOpOrder()
        # ⚠️ USD 기본 precision: AddTranslateOp=double, **AddOrientOp=float**. set_ee_target_pose
        #   는 둘 다 double(Vec3d/Quatd)로 쓰므로 orient 도 PrecisionDouble 로 맞춘다(타입 불일치 방지).
        xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    return xform.GetPrim()


def set_ee_target_pose(stage, position, quaternion_wxyz, prim_path: str = EE_TARGET_PRIM):
    """ee_target prim 의 **world pose** 설정(매 에피소드 호출). position=(x,y,z), quaternion=(w,x,y,z).
    TF 노드가 설정된 planning frame 기준 상대변환을 계산하므로 여기엔 world 좌표(샘플러 출력)를 그대로 쓴다."""
    xformable = UsdGeom.Xformable(stage.GetPrimAtPath(prim_path))
    ops = {op.GetOpType(): op for op in xformable.GetOrderedXformOps()}
    translate_op = ops.get(UsdGeom.XformOp.TypeTranslate)
    orient_op = ops.get(UsdGeom.XformOp.TypeOrient)
    if translate_op is None or orient_op is None:
        raise RuntimeError(f"{prim_path}: ensure_ee_target_prim 선행 필요(translate/orient op 부재)")
    real, imag_x, imag_y, imag_z = quaternion_wxyz
    translate_op.Set(Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])))
    orient_op.Set(Gf.Quatd(float(real), Gf.Vec3d(float(imag_x), float(imag_y), float(imag_z))))


# ─────────────────────────── OmniGraph 빌더 ───────────────────────────

def build_ee_target_bridge(stage, graph_prim, planning_frame_prim, ee_target_prim,
                           motion, domain_id):
    """Diagnostic ee_target TF + atomic right command/status + home request.

    Args:
        stage:               USD stage.
        graph_prim:          OmniGraph 경로(예 EE_TARGET_GRAPH).
        planning_frame_prim: TF parent = cyclo URDF base frame prim(예 /World/Robot/.../world/base_link).
        ee_target_prim:      TF child = ee_target Xform prim(EE_TARGET_PRIM). world pose 를 여기 쓴다.
        motion:              config_loader.MotionSpec.
        domain_id:           ROS_DOMAIN_ID.
    """
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.prims import set_targets
    enable_extension("isaacsim.ros2.bridge")

    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                ("QoS", "isaacsim.ros2.bridge.ROS2QoSProfile"),
                ("PubRightCommand", "isaacsim.ros2.bridge.ROS2Publisher"),
                ("SubRightStatus", "isaacsim.ros2.bridge.ROS2Subscriber"),
                ("PubHome", "isaacsim.ros2.bridge.ROS2Publisher"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("QoS.inputs:createProfile", "Custom"),
                ("QoS.inputs:history", "keepLast"),
                ("QoS.inputs:reliability", "reliable"),
                ("QoS.inputs:depth", 10),
                ("PubRightCommand.inputs:messagePackage", "std_msgs"),
                ("PubRightCommand.inputs:messageSubfolder", "msg"),
                ("PubRightCommand.inputs:messageName", "Float64MultiArray"),
                ("PubRightCommand.inputs:topicName", motion.right_command_topic),
                ("PubRightCommand.inputs:queueSize", 10),
                ("SubRightStatus.inputs:messagePackage", "std_msgs"),
                ("SubRightStatus.inputs:messageSubfolder", "msg"),
                ("SubRightStatus.inputs:messageName", "Float64MultiArray"),
                ("SubRightStatus.inputs:topicName", motion.right_status_topic),
                ("SubRightStatus.inputs:queueSize", 10),
                ("PubHome.inputs:messagePackage", "std_msgs"),
                ("PubHome.inputs:messageSubfolder", "msg"),
                ("PubHome.inputs:messageName", "Int32"),
                ("PubHome.inputs:topicName", motion.home_signal_topic),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "PublishTF.inputs:execIn"),
                ("OnTick.outputs:tick", "PubRightCommand.inputs:execIn"),
                ("OnTick.outputs:tick", "SubRightStatus.inputs:execIn"),
                ("OnTick.outputs:tick", "PubHome.inputs:execIn"),
                ("Context.outputs:context", "PublishTF.inputs:context"),
                ("Context.outputs:context", "PubRightCommand.inputs:context"),
                ("Context.outputs:context", "SubRightStatus.inputs:context"),
                ("Context.outputs:context", "PubHome.inputs:context"),
                ("QoS.outputs:qosProfile", "PubRightCommand.inputs:qosProfile"),
                ("QoS.outputs:qosProfile", "SubRightStatus.inputs:qosProfile"),
                ("ReadSimTime.outputs:simulationTime", "PublishTF.inputs:timeStamp"),
            ],
        },
    )
    # TF parent/child 관계 지정(set_targets — ArticulationController.targetPrim 과 동일 방식).
    set_targets(prim=stage.GetPrimAtPath(f"{graph_prim}/PublishTF"),
                attribute="inputs:parentPrim", target_prim_paths=[planning_frame_prim])
    set_targets(prim=stage.GetPrimAtPath(f"{graph_prim}/PublishTF"),
                attribute="inputs:targetPrims", target_prim_paths=[ee_target_prim])


def build_left_observation_bridge(
    stage,
    graph_prim,
    planning_frame_prim,
    left_target_prim,
    observation,
    domain_id,
):
    """왼팔 link7 목표 TF, align/lock 요청, relay ack 구독 그래프를 만든다."""
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.prims import set_targets
    enable_extension("isaacsim.ros2.bridge")

    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                ("PubAlign", "isaacsim.ros2.bridge.ROS2Publisher"),
                ("PubLock", "isaacsim.ros2.bridge.ROS2Publisher"),
                ("SubAlignStatus", "isaacsim.ros2.bridge.ROS2Subscriber"),
                ("SubLockStatus", "isaacsim.ros2.bridge.ROS2Subscriber"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("PubAlign.inputs:messagePackage", "std_msgs"),
                ("PubAlign.inputs:messageSubfolder", "msg"),
                ("PubAlign.inputs:messageName", "Int32"),
                ("PubAlign.inputs:topicName", observation.align_signal_topic),
                ("PubLock.inputs:messagePackage", "std_msgs"),
                ("PubLock.inputs:messageSubfolder", "msg"),
                ("PubLock.inputs:messageName", "Int32"),
                ("PubLock.inputs:topicName", observation.lock_signal_topic),
                ("SubAlignStatus.inputs:messagePackage", "std_msgs"),
                ("SubAlignStatus.inputs:messageSubfolder", "msg"),
                ("SubAlignStatus.inputs:messageName", "Int32"),
                ("SubAlignStatus.inputs:topicName", observation.align_status_topic),
                ("SubLockStatus.inputs:messagePackage", "std_msgs"),
                ("SubLockStatus.inputs:messageSubfolder", "msg"),
                ("SubLockStatus.inputs:messageName", "Int32"),
                ("SubLockStatus.inputs:topicName", observation.lock_status_topic),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "PublishTF.inputs:execIn"),
                ("OnTick.outputs:tick", "PubAlign.inputs:execIn"),
                ("OnTick.outputs:tick", "PubLock.inputs:execIn"),
                ("OnTick.outputs:tick", "SubAlignStatus.inputs:execIn"),
                ("OnTick.outputs:tick", "SubLockStatus.inputs:execIn"),
                ("Context.outputs:context", "PublishTF.inputs:context"),
                ("Context.outputs:context", "PubAlign.inputs:context"),
                ("Context.outputs:context", "PubLock.inputs:context"),
                ("Context.outputs:context", "SubAlignStatus.inputs:context"),
                ("Context.outputs:context", "SubLockStatus.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", "PublishTF.inputs:timeStamp"),
            ],
        },
    )
    set_targets(
        prim=stage.GetPrimAtPath(f"{graph_prim}/PublishTF"),
        attribute="inputs:parentPrim",
        target_prim_paths=[planning_frame_prim],
    )
    set_targets(
        prim=stage.GetPrimAtPath(f"{graph_prim}/PublishTF"),
        attribute="inputs:targetPrims",
        target_prim_paths=[left_target_prim],
    )


def build_head_observation_bridge(graph_prim, observation, domain_id):
    """Publish one atomic two-joint head command and receive dispatch status.

    Isaac's bundled Python does not own the real robot trajectory type. The
    external relay converts this atomic standard array into the
    ``trajectory_msgs/JointTrajectory`` used by both hardware and simulation.
    """
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")

    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("QoS", "isaacsim.ros2.bridge.ROS2QoSProfile"),
                ("PubCommand", "isaacsim.ros2.bridge.ROS2Publisher"),
                ("SubStatus", "isaacsim.ros2.bridge.ROS2Subscriber"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("QoS.inputs:createProfile", "Custom"),
                ("QoS.inputs:history", "keepLast"),
                ("QoS.inputs:reliability", "reliable"),
                ("QoS.inputs:depth", 10),
                ("PubCommand.inputs:messagePackage", "std_msgs"),
                ("PubCommand.inputs:messageSubfolder", "msg"),
                ("PubCommand.inputs:messageName", "Float64MultiArray"),
                ("PubCommand.inputs:topicName", observation.command_topic),
                ("PubCommand.inputs:queueSize", 10),
                ("SubStatus.inputs:messagePackage", "std_msgs"),
                ("SubStatus.inputs:messageSubfolder", "msg"),
                ("SubStatus.inputs:messageName", "Float64MultiArray"),
                ("SubStatus.inputs:topicName", observation.status_topic),
                ("SubStatus.inputs:queueSize", 10),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "PubCommand.inputs:execIn"),
                ("OnTick.outputs:tick", "SubStatus.inputs:execIn"),
                ("Context.outputs:context", "PubCommand.inputs:context"),
                ("Context.outputs:context", "SubStatus.inputs:context"),
                ("QoS.outputs:qosProfile", "PubCommand.inputs:qosProfile"),
                ("QoS.outputs:qosProfile", "SubStatus.inputs:qosProfile"),
            ],
        },
    )


def _articulation_root_path(stage, root_path):
    """robot_prim 하위에서 articulation root(UsdPhysics.ArticulationRootAPI 적용 prim)를 찾는다.

    ROS2PublishJointState 의 targetPrim 은 **정확한 articulation root** 여야 한다 — physx tensor API
    가 prim 패턴을 엄격 매칭하므로, IsaacArticulationController 처럼 하위를 관대하게 탐색하지 않는다.
    모바일 매니퓰레이터는 root API 가 보통 base(body_link) 에 있어 /World/Robot(Xform 래퍼)로는
    'Failed to find articulation' 이 난다. 못 찾으면 root_path 그대로 fallback."""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    if root and root.IsValid():
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                return str(prim.GetPath())
    return root_path


def build_sim_state_bridge(stage, graph_prim, robot_prim, joint_states_topic, domain_id):
    """auto 전용 Isaac→ROS 발행: /clock(sim time) + /joint_states(팔 실제 관절상태).

    robot 측 ros2_control(use_sim_time=true)의 **컨트롤러 활성·JTC 구동·move_group 현재상태**에 필수.
    teleop 은 Isaac 이 joint command 를 *구독*만 하면 돼서 불필요(이 발행 브리지는 mode_auto 만 호출).
    - PublishClock 없으면: use_sim_time 컨트롤러 update 루프가 sim time 0 에 멈춰
      'Switch controller timed out after 5s' 로 활성 실패.
    - PublishJointState: topic_based HW(JointStateTopicSystem)가 이 토픽에서 상태를 읽음
      (이름 매칭이라 base/head 등 여분 관절은 무시). robot JSB 는 /arm ns 라 토픽 충돌 없음.
      targetPrim 은 articulation root(아래 _articulation_root_path 로 해석) — /World/Robot 직접 X.
    """
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.prims import set_targets
    enable_extension("isaacsim.ros2.bridge")
    articulation_root = _articulation_root_path(stage, robot_prim)
    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("PublishClock.inputs:topicName", "/clock"),
                ("PublishJointState.inputs:topicName", joint_states_topic),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "PublishClock.inputs:execIn"),
                ("OnTick.outputs:tick", "PublishJointState.inputs:execIn"),
                ("Context.outputs:context", "PublishClock.inputs:context"),
                ("Context.outputs:context", "PublishJointState.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
                ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
            ],
        },
    )
    set_targets(prim=stage.GetPrimAtPath(f"{graph_prim}/PublishJointState"),
                attribute="inputs:targetPrim", target_prim_paths=[articulation_root])
    print(f"  [sim_state] /clock + /joint_states 발행 | articulation root={articulation_root}")


# ─────────────────────────── command/status helpers ───────────────────────────

def _set_publisher_data(graph_prim: str, node_name: str, value: int):
    """generic ROS2Publisher 노드의 std_msgs/Int32 data 입력 설정(연속 발행됨).
    ⚠️ data attr 정확 경로(`inputs:data`)는 Isaac 5.1 generic publisher 스키마에 의존 — 컨테이너 확정."""
    og.Controller.attribute(f"{graph_prim}/{node_name}.inputs:data").set(int(value))


def _set_publisher_array(graph_prim: str, node_name: str, values):
    data = [float(value) for value in values]
    attribute = og.Controller.attribute(
        f"{graph_prim}/{node_name}.inputs:data"
    )
    og.Controller.set(attribute, data)


def set_right_command(values, graph_prim: str = EE_TARGET_GRAPH):
    """Level-publish one validated atomic right command envelope."""
    envelope.decode_right_command(values)
    _set_publisher_array(graph_prim, "PubRightCommand", values)


def clear_right_command(graph_prim: str = EE_TARGET_GRAPH):
    """Replace the current right command with the reserved all-zero IDLE."""
    _set_publisher_array(
        graph_prim, "PubRightCommand", envelope.right_idle_envelope()
    )


def request_home(graph_prim: str, request_id: int):
    """Request the existing exact bimanual joint-space home."""
    _set_publisher_data(graph_prim, "PubHome", request_id)


def request_left_align(graph_prim: str, request_id: int):
    """왼팔 unlock 뒤 observation MoveL 발행을 요청한다."""
    _set_publisher_data(graph_prim, "PubAlign", request_id)


def request_left_lock(graph_prim: str, request_id: int):
    """현재 측정 자세에서 왼팔 QP velocity bound 잠금을 요청한다."""
    _set_publisher_data(graph_prim, "PubLock", request_id)


def set_head_command(values, graph_prim: str = HEAD_TARGET_GRAPH):
    """Level-publish one validated atomic head command envelope."""
    envelope.decode_head_command(values)
    _set_publisher_array(graph_prim, "PubCommand", values)


def clear_head_command(graph_prim: str = HEAD_TARGET_GRAPH):
    """Replace the current head command with the reserved all-zero IDLE."""
    _set_publisher_array(
        graph_prim, "PubCommand", envelope.head_idle_envelope()
    )


def clear_left_align(graph_prim: str):
    """완료/실패한 align level 신호를 0으로 내려 relay 재시도를 멈춘다."""
    _set_publisher_data(graph_prim, "PubAlign", 0)


def clear_left_lock(graph_prim: str):
    """완료한 lock level 신호를 0으로 내린다."""
    _set_publisher_data(graph_prim, "PubLock", 0)


def _subscriber_int(graph_prim: str, node_name: str) -> int:
    """generic ROS2Subscriber의 최신 std_msgs/Int32 data. 미수신/미구성은 0."""
    try:
        attribute = og.Controller.attribute(
            f"{graph_prim}/{node_name}.outputs:data"
        )
        value = og.Controller.get(attribute)
    except Exception:  # noqa: BLE001 - Isaac 버전별 동적 attr materialize 시점 방어
        return 0
    return int(value) if value is not None else 0


def _subscriber_array(graph_prim: str, node_name: str) -> tuple:
    """Latest Float64MultiArray data; unavailable/dynamic attr pending -> ()."""
    try:
        value = og.Controller.attribute(
            f"{graph_prim}/{node_name}.outputs:data"
        ).get()
    except Exception:  # noqa: BLE001 - dynamic attr materialization is async
        return ()
    if value is None:
        return ()
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return ()


def right_command_status(graph_prim: str = EE_TARGET_GRAPH) -> tuple:
    """Latest atomic right dispatch status array."""
    return _subscriber_array(graph_prim, "SubRightStatus")


def left_align_status(graph_prim: str = LEFT_TARGET_GRAPH) -> int:
    """relay가 unlock+왼팔 MoveL 발행까지 완료한 최신 request-id."""
    return _subscriber_int(graph_prim, "SubAlignStatus")


def left_lock_status(graph_prim: str = LEFT_TARGET_GRAPH) -> int:
    """relay가 왼팔 재잠금까지 완료한 최신 request-id."""
    return _subscriber_int(graph_prim, "SubLockStatus")


def head_command_status(graph_prim: str = HEAD_TARGET_GRAPH) -> tuple:
    """Latest atomic head JointTrajectory dispatch status array."""
    return _subscriber_array(graph_prim, "SubStatus")
