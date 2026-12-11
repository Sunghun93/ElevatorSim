#!/usr/bin/env python3
"""joint_trajectory_to_joint_state_relay.py — JointTrajectory → JointState relay (다중 입력 병합).

Isaac Sim 의 native OmniGraph ROS2 브리지는 *JointState* subscriber 만 있고 JointTrajectory
subscriber 가 없다. 이 노드는 하나 이상의 `trajectory_msgs/JointTrajectory` 토픽의 **최신 점**을
모아 **단일 `sensor_msgs/JointState`** 로 합쳐 `/isaac/joint_command` 에 발행한다(이름 passthrough).

세 사용 경로:
  1. teleop(leader) — 단일 입력: OMY-L100 leader 의 `arm_controller/joint_trajectory`(omy_joint1~6)
     → JointState. `command_in_topic`(단일) 만 지정.
  2. auto(cyclo MoveL) — 다중 입력: cyclo ai_worker_movel_controller 가 좌/우 팔을 **두 토픽**
     (`/leader/joint_trajectory_command_broadcaster_{right,left}/joint_trajectory`)에 100Hz 로
     연발행하고 head observation relay가 표준 head trajectory 토픽을 발행한다. 이를 각각
     인스턴스로 relay 하면 Isaac 60Hz tick 이 tick 당 **마지막 메시지만** 소비해
     한쪽 팔(먼저 발행되는 왼팔)이 계통적으로 굶는다. → 여기서 **좌+우 최신 점을 14관절 단일
     상태로 유지하면서 head 2축도 같은 JointState에 병합** 발행한다. → 어느 tick 이든 양팔과
     head 명령이 모두 실린다. `command_in_topics`(목록) 로 세 토픽 지정.
  3. ACT inference — Cyclo의 좌·우 팔, head, lift 네 action 토픽을 병합한다.
     `interface_path`에 FFW SG2 `robot_interface.yaml`을 주면 입력과 출력 토픽을 같은
     와이어 계약에서 읽으므로 런북과 relay 설정이 어긋나지 않는다.

WHERE THIS RUNS: ROS2(rclpy) + 해당 transport(zenoh) 가 있는 컨테이너.
  - teleop: leader 컨테이너(frontier-robot-leader-sim).
  - auto:   ai_worker 컨테이너(robotis/ai-worker) — cyclo movel 과 동일 graph(zenoh/domain 30).
Isaac Sim 번들 파이썬엔 rclpy 가 없어 이 relay 는 Isaac 밖에서 돈다(ABI 분리).

Run (예 — auto 병합):
    python3 joint_trajectory_to_joint_state_relay.py --ros-args \
        -p command_in_topics:="[/leader/joint_trajectory_command_broadcaster_right/joint_trajectory,\
/leader/joint_trajectory_command_broadcaster_left/joint_trajectory,\
/leader/joystick_controller_left/joint_trajectory]" \
        -p command_out_topic:=/isaac/joint_command
Run (예 — teleop 단일, 하위호환):
    python3 joint_trajectory_to_joint_state_relay.py --ros-args \
        -p command_in_topic:=/arm/arm_controller/joint_trajectory
Run (예 — ACT inference, interface 계약 사용):
    python3 joint_trajectory_to_joint_state_relay.py --ros-args \
        -p interface_path:=/workspace/frontier_simulation/source/isaac_sim/robot/ffw_sg2/robot_interface.yaml
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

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
            "command_in_topic", "/arm/arm_controller/joint_trajectory"
        ).get_parameter_value().string_value
        command_out_topic = self.declare_parameter(
            "command_out_topic", "/isaac/joint_command"
        ).get_parameter_value().string_value.strip()

        if interface_path:
            self.input_topics, self.command_out_topic = load_interface_topics(interface_path)
            self.get_logger().info(f"relay topic 계약 로드: {Path(interface_path).resolve()}")
        else:
            self.input_topics = [
                str(topic).strip()
                for topic in (list(input_topics) if input_topics else [single_topic])
            ]
            self.command_out_topic = command_out_topic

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
