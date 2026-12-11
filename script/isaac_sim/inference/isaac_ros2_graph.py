"""isaac_ros2_graph — Isaac OmniGraph ROS2 브리지 빌더 (추론 러너 공유, 로봇 비의존).

추론 씬이 쓰는 ROS2 브리지 그래프 빌더 모음. de-risk 스크립트(robot/test_*)에서 검증된 로직을
재사용 가능한 순수 함수로 추출 — (graph_prim, articulation_root, topic, domain_id) 등 인자만 받고
로봇 specifics 는 모른다.

- `build_action_subscribe_graph`  : /isaac/joint_command(JointState) 구독 → ArticulationController (액션, teleop 공유)
- `build_jointstate_publish_graph`: articulation 전체 DOF → JointState 발행 (V1 관측)
- `build_camera_publish_graph`    : render product 당 ROS2CameraHelper(rgb raw) 발행 (V2 관측)

⚠️ Isaac 컨텍스트 전용(og/pxr import) — AppLauncher 기동 후에만 import 가능.
검증/함정: PLAN_vla_inference_bridge.md §6 + [[isaac-jointstate-publish-gotchas]].
"""
import omni.graph.core as og
from isaacsim.core.utils.prims import set_targets
from pxr import Usd, UsdPhysics


def isaac_raw_topic(camera_name: str) -> str:
    """Isaac 가 raw Image 를 내는 중간 토픽 규약. image_republisher 와 **반드시 일치**."""
    return f"/isaac/{camera_name}/image_raw"


def find_articulation_root(stage, container_path: str) -> str:
    """container_path 아래에서 ArticulationRootAPI 가진 prim 을 찾는다(없으면 container 그대로).

    USD 를 prim_path 에 reference 하면 root 가 자식에 올 수 있다(frontier=`/World/Robot/base_link`).
    ROS2Publish/Subscribe 노드의 targetPrim 은 정확한 root 를 요구한다."""
    container_prim = stage.GetPrimAtPath(container_path)
    if container_prim and container_prim.IsValid():
        for prim in Usd.PrimRange(container_prim):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                return prim.GetPath().pathString
    return container_path


def build_action_subscribe_graph(graph_prim, stage, articulation_root, command_topic, domain_id):
    """OnPlaybackTick → ROS2SubscribeJointState(command_topic) → IsaacArticulationController.

    메시지 jointNames 만 구동(나머지 DOF 는 현재 타겟 유지). teleop·추론 공유 액션 경로."""
    graph, _, _, _ = og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("SubscribeJointState.inputs:topicName", command_topic),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
                ("OnTick.outputs:tick", "ArticulationController.inputs:execIn"),
                ("Context.outputs:context", "SubscribeJointState.inputs:context"),
                ("SubscribeJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
                ("SubscribeJointState.outputs:positionCommand",
                 "ArticulationController.inputs:positionCommand"),
            ],
        },
    )
    set_targets(prim=stage.GetPrimAtPath(f"{graph_prim}/ArticulationController"),
                attribute="inputs:targetPrim", target_prim_paths=[articulation_root])
    return graph


def build_jointstate_publish_graph(graph_prim, stage, articulation_root, topic, domain_id):
    """OnPlaybackTick → ROS2Context/ReadSimTime → ROS2PublishJointState(articulation_root, topic).

    articulation 전체 DOF 발행(5.1 노드 subset 미지원). 그룹 분배는 joint_state_splitter 담당.
    ⚠️ 물리 device=cpu 필요(GPU 면 DOF 텐서 device 버그). reset 후 호출(physx 뷰 존재해야 함)."""
    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("PublishJointState.inputs:topicName", topic),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "PublishJointState.inputs:execIn"),
                ("Context.outputs:context", "PublishJointState.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
            ],
        },
    )
    set_targets(prim=stage.GetPrimAtPath(f"{graph_prim}/PublishJointState"),
                attribute="inputs:targetPrim", target_prim_paths=[articulation_root])


def build_camera_publish_graph(graph_prim, camera_specs, domain_id):
    """OnPlaybackTick → ROS2Context + 카메라별 ROS2CameraHelper(rgb raw).

    camera_specs: [(name, render_product_path, raw_topic), ...] — render product 는 호출측이 생성."""
    create_nodes = [
        ("OnTick", "omni.graph.action.OnPlaybackTick"),
        ("Context", "isaacsim.ros2.bridge.ROS2Context"),
    ]
    set_values = [("Context.inputs:domain_id", domain_id)]
    connections = []
    for name, render_product_path, raw_topic in camera_specs:
        node_key = f"CameraHelper_{name}"
        create_nodes.append((node_key, "isaacsim.ros2.bridge.ROS2CameraHelper"))
        set_values += [
            (f"{node_key}.inputs:topicName", raw_topic),
            (f"{node_key}.inputs:frameId", name),
            (f"{node_key}.inputs:type", "rgb"),
            (f"{node_key}.inputs:renderProductPath", render_product_path),
        ]
        connections += [
            ("OnTick.outputs:tick", f"{node_key}.inputs:execIn"),
            ("Context.outputs:context", f"{node_key}.inputs:context"),
        ]
    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: create_nodes,
            og.Controller.Keys.SET_VALUES: set_values,
            og.Controller.Keys.CONNECT: connections,
        },
    )


def build_fixed_odometry_graph(graph_prim, spec, domain_id):
    """Sim-ticked odometry; caller validates fixed root and updates actual world pose."""
    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishOdometry", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("PublishOdometry.inputs:topicName", spec.topic),
                ("PublishOdometry.inputs:odomFrameId", spec.frame_id),
                ("PublishOdometry.inputs:chassisFrameId", spec.child_frame_id),
                ("PublishOdometry.inputs:publishRawVelocities", True),
                ("PublishOdometry.inputs:linearVelocity", [0., 0., 0.]),
                ("PublishOdometry.inputs:angularVelocity", [0., 0., 0.]),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "PublishOdometry.inputs:execIn"),
                ("Context.outputs:context", "PublishOdometry.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", "PublishOdometry.inputs:timeStamp"),
            ],
        },
    )


def update_fixed_odometry_pose(graph_prim, pose):
    # Isaac Lab root_state uses WXYZ; ROS2PublishOdometry's quatd input is XYZW.
    og.Controller.set(og.Controller.attribute(graph_prim + "/PublishOdometry.inputs:position"), pose[:3])
    og.Controller.set(og.Controller.attribute(graph_prim + "/PublishOdometry.inputs:orientation"),
                      [pose[4], pose[5], pose[6], pose[3]])
