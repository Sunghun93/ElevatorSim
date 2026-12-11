#!/usr/bin/env python3
"""joint_trajectory_to_joint_state_relay.py — JointTrajectory → JointState relay (다중 입력 병합).

Isaac Sim 의 native OmniGraph ROS2 브리지는 *JointState* subscriber 만 있고 JointTrajectory
subscriber 가 없다. 이 노드는 하나 이상의 `trajectory_msgs/JointTrajectory` 토픽의 **최신 점**을
모아 **단일 `sensor_msgs/JointState`** 로 합쳐 `/isaac/joint_command` 에 발행한다(이름 passthrough).

기본 설정은 FFW_SG2 robot_interface.yaml의 좌·우 팔, head, lift 입력 네 개를 사용한다.
각 입력의 첫 메시지를 받은 뒤 최신 목표를 하나의 JointState로 발행한다. auto 수집에서
Cyclo MoveL을 사용할 때는 실제 발행되는 세 입력(좌·우 팔과 head)을 지정한다.
실제 리더를 사용하는 FFW_SG2 teleop은 leader_teleop_adapter.py가 담당한다.

ROS 2 Python 환경에서 Isaac과 같은 Zenoh 라우터와 ROS 도메인을 사용한다.
ACT inference (FFW_SG2 기본 프로필):
    python3 joint_trajectory_to_joint_state_relay.py
auto 수집 (Cyclo MoveL):
    python3 joint_trajectory_to_joint_state_relay.py --ros-args \
        -p command_in_topics:="[/leader/joint_trajectory_command_broadcaster_right/joint_trajectory, \
/leader/joint_trajectory_command_broadcaster_left/joint_trajectory, \
/leader/joystick_controller_left/joint_trajectory]"
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

_DEFAULT_INTERFACE = (Path(__file__).resolve().parents[5] / "source/isaac_sim/robot"
                      / "ffw_sg2/robot_interface.yaml")

# 토픽 계약 로더는 ROS가 없는 호스트 단위 테스트에서도 import 가능해야 한다.
try:
    import rclpy
    from rclpy.node import Node
    from rcl_interfaces.msg import ParameterDescriptor
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory
    _ROS_IMPORT_ERROR = None
except ModuleNotFoundError as error:  # pragma: no cover - ROS 컨테이너 밖 host-test 경로
    rclpy = None
    _ROS_IMPORT_ERROR = error

    class Node:  # class 선언만 허용; main/인스턴스 생성은 아래에서 명확히 차단
        pass

    ParameterDescriptor = None
    JointState = None
    JointTrajectory = None


def load_interface_topics(interface_path):
    """robot_interface.yaml에서 relay의 (입력 목록, 출력 토픽)을 읽고 검증한다.

    ROS 노드를 만들지 않는 순수 함수라 계약 테스트에서도 그대로 사용한다.
    """
    path = Path(interface_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"robot_interface.yaml 없음: {path}")
    with path.open(encoding="utf-8") as file_handle:
        data = yaml.safe_load(file_handle) or {}
    action = data.get("action") or {}
    input_topics = action.get("command_in_topics")
    output_topic = str(action.get("command_topic") or "").strip()

    if not isinstance(input_topics, (list, tuple)) or not input_topics:
        raise ValueError(
            "robot_interface action.command_in_topics 는 비어있지 않은 목록이어야 합니다"
        )
    input_topics = [str(topic).strip() for topic in input_topics]
    if any(not topic for topic in input_topics):
        raise ValueError("robot_interface command_in_topics 에 빈 토픽은 허용하지 않습니다")
    if len(set(input_topics)) != len(input_topics):
        raise ValueError(f"중복 command_in_topics는 허용하지 않습니다: {input_topics}")
    if not output_topic:
        raise ValueError("robot_interface action.command_topic 은 비어 있을 수 없습니다")
    if output_topic in input_topics:
        raise ValueError(
            f"relay 입력과 출력 토픽은 달라야 합니다: {output_topic}"
        )
    return input_topics, output_topic


class JointTrajectoryToJointStateRelay(Node):
    """하나 이상의 JointTrajectory 최신 점을 병합해 단일 JointState 로 재발행."""

    def __init__(self):
        super().__init__("joint_trajectory_to_joint_state_relay")

        # interface_path(최우선), 다중 입력 또는 단일 입력(하위호환) 순서로 결정한다.
        interface_path = self.declare_parameter(
            "interface_path", ""
        ).get_parameter_value().string_value.strip()

        # ⚠️ 빈 리스트 기본값은 rclpy 가 BYTE_ARRAY 로 추론해 string_array override 를 거부할 수 있어
        #    dynamic_typing 으로 선언(override 시 타입 재결정 허용).
        input_topics = self.declare_parameter(
            "command_in_topics", [], ParameterDescriptor(dynamic_typing=True)
        ).get_parameter_value().string_array_value
        single_topic = self.declare_parameter(
            "command_in_topic", ""
        ).get_parameter_value().string_value.strip()

        if interface_path or not (input_topics or single_topic):
            path = Path(interface_path) if interface_path else _DEFAULT_INTERFACE
            self.input_topics, default_output = load_interface_topics(path)
            self.get_logger().info(f"relay topic 계약 로드: {path.resolve()}")
        else:
            self.input_topics = [topic.strip() for topic in (input_topics or [single_topic])]
            default_output = "/isaac/joint_command"

        command_out_topic = self.declare_parameter(
            "command_out_topic", default_output
        ).get_parameter_value().string_value.strip()
        self.command_out_topic = default_output if interface_path else command_out_topic

        if not self.input_topics or any(not topic for topic in self.input_topics):
            raise ValueError("command_in_topics/command_in_topic은 비어 있지 않은 토픽이어야 합니다")
        if len(set(self.input_topics)) != len(self.input_topics):
            raise ValueError(f"중복 command_in_topics는 허용하지 않습니다: {self.input_topics}")

        if not self.command_out_topic:
            raise ValueError("command_out_topic은 비어 있을 수 없습니다")
        if self.command_out_topic in self.input_topics:
            raise ValueError(
                f"relay 입력과 출력 토픽은 달라야 합니다: {self.command_out_topic}"
            )

        # 토픽별 최신 (joint_names, positions) — 병합 시 이 캐시를 concat.
        self.latest_by_topic = {}

        self.command_publisher = self.create_publisher(
            JointState, self.command_out_topic, 10
        )
        # 각 입력 토픽마다 구독 — 콜백은 어느 토픽인지 알아야 캐시를 갱신하므로 클로저로 topic 바인딩.
        self.subscriptions_list = []
        for topic in self.input_topics:
            sub = self.create_subscription(
                JointTrajectory, topic,
                lambda msg, source_topic=topic: self._on_trajectory(source_topic, msg), 10
            )
            self.subscriptions_list.append(sub)
        self.forwarded_count = 0
        self.get_logger().info(
            f"relay up: {self.input_topics} (JointTrajectory ×{len(self.input_topics)}) "
            f"-> {self.command_out_topic} (병합 JointState)"
        )

    def _on_trajectory(self, source_topic: str, trajectory: JointTrajectory):
        if not trajectory.points:
            return  # empty trajectory — nothing to command

        # 최신 점(=현재 목표). 다중 점이면 마지막 waypoint(위치 teleop 에 충분).
        latest_point = trajectory.points[-1]
        names = list(trajectory.joint_names)
        positions = list(latest_point.positions)
        # 방어: 이름 없거나 이름/위치 길이 불일치면 무시(병합 JointState 의 name/position 길이 정합 보장).
        if not names or len(names) != len(positions) or len(set(names)) != len(names):
            self.get_logger().warn(
                f"{source_topic}: joint_names({len(names)})/positions({len(positions)}) "
                f"불일치·빈 이름·중복 이름 — 이 메시지 무시")
            return
        if not all(math.isfinite(position) for position in positions):
            self.get_logger().warn(f"{source_topic}: 유한하지 않은 joint position — 이 메시지 무시")
            return
        self.latest_by_topic[source_topic] = (names, positions)

        # 다중 입력은 모든 팔의 첫 명령이 도착한 뒤부터만 내보낸다. 그렇지 않으면
        # 시작 직후 한쪽 팔만 담긴 JointState가 "병합 명령"으로 발행된다.
        missing_topics = [
            topic for topic in self.input_topics if topic not in self.latest_by_topic
        ]
        if missing_topics:
            return

        # 캐시된 모든 입력의 최신 상태를 concat → 단일 JointState(양팔 모두 실림).
        merged_names = []
        merged_positions = []
        for topic in self.input_topics:
            names, positions = self.latest_by_topic[topic]
            merged_names.extend(names)
            merged_positions.extend(positions)
        if len(set(merged_names)) != len(merged_names):
            self.get_logger().warn(
                f"입력 토픽 간 중복 joint name — 병합 명령 무시: {merged_names}"
            )
            return

        joint_state = JointState()
        joint_state.header.stamp = self.get_clock().now().to_msg()
        joint_state.name = merged_names
        joint_state.position = merged_positions
        # velocity/effort intentionally left empty — Isaac drives by position.

        self.command_publisher.publish(joint_state)

        self.forwarded_count += 1
        if self.forwarded_count == 1 or self.forwarded_count % 200 == 0:
            self.get_logger().info(
                f"forwarded {self.forwarded_count} commands "
                f"(merged {len(self.latest_by_topic)} inputs, joints={joint_state.name})"
            )


def main():
    if rclpy is None:
        raise RuntimeError(
            "joint relay 실행에는 ROS2 Python 패키지가 필요합니다"
        ) from _ROS_IMPORT_ERROR
    rclpy.init()
    relay_node = JointTrajectoryToJointStateRelay()
    try:
        rclpy.spin(relay_node)
    except KeyboardInterrupt:
        pass
    finally:
        relay_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
