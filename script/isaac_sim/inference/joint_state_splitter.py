#!/usr/bin/env python3
"""joint_state_splitter.py — V1: Isaac 전체 JointState → 그룹별 JointState 분배.

Isaac `ROS2PublishJointState` 는 articulation **전체 DOF**(frontier=16)를 한 토픽
(`joint_states_source`)에 발행한다. 그러나:
  - Isaac 5.1 PublishJointState 는 관절 subset 발행을 지원하지 않고,
  - GR00T RobotClient 는 그룹 토픽에서 받은 position 배열을 **통째로** 그 그룹 상태로 쓴다
    (joint_names 로 선별하지 않음), 게다가 Isaac DOF 순서 ≠ 학습 순서.
→ 이 노드가 source 의 JointState 에서 각 그룹의 joints 를 **이름으로 select + reorder** 해
  그룹 토픽(/arm/joint_states 등)으로 재발행한다. (relay·image republisher 와 같은 어댑터 계층.)

WHERE THIS RUNS: leader 컨테이너(py3.12, rclpy). Isaac py3.11 은 rclpy 불가 — relay 와 같은 자리.
config_loader(scene_assembler 의존) 대신 robot_interface.yaml 을 직접 읽는다(relay 와 동일 standalone).
transport=Zenoh → 호스트 `rmw_zenoh_cpp rmw_zenohd` 라우터 필요.

실행(leader 컨테이너, ROS2 sourced):
    python3 joint_state_splitter.py \
        --ros-args -p interface_path:=/workspace/frontier_simulation/source/isaac_sim/robot/frontier/robot_interface.yaml
"""


def resolve_indices(source_names, wanted_joints):
    """source 의 name 목록에서 wanted_joints 각각의 인덱스를 순서대로 반환.

    하나라도 source 에 없으면 None(전체 메시지가 아직 안 왔거나 이름 불일치 — 발행 skip).
    이 인덱스로 position/velocity 를 select + reorder 한다(순수 함수, host-test 대상)."""
    index_of = {name: idx for idx, name in enumerate(source_names)}
    indices = []
    for joint in wanted_joints:
        if joint not in index_of:
            return None
        indices.append(index_of[joint])
    return indices


def reorder(values, indices):
    """values 를 indices 순서로 추출. 길이 부족(velocity 비었음 등)이면 빈 목록."""
    if not values or any(idx >= len(values) for idx in indices):
        return []
    return [values[idx] for idx in indices]


def load_groups(interface_path):
    """robot_interface.yaml → (source_topic, [(topic, joints, rate_hz), ...]).

    splitter 가 쓰는 필드만 yaml 로 직접 읽는다(config_loader 비의존 — leader 컨테이너용 standalone).
    스키마/검증의 진실원은 config_loader.load_robot_interface 이며, 여기선 최소 필드만 취한다."""
    import yaml
    with open(interface_path) as file_handle:
        data = yaml.safe_load(file_handle) or {}
    observation = data.get("observation") or {}
    source_topic = observation.get("joint_states_source")
    if not source_topic:
        raise ValueError(f"{interface_path}: observation.joint_states_source 필수")
    groups = []
    for entry in (observation.get("joint_states") or []):
        topic = entry["topic"]
        joints = [str(name) for name in entry["joints"]]
        rate_hz = float(entry.get("rate_hz", 0.0))
        groups.append((topic, joints, rate_hz))
    if not groups:
        raise ValueError(f"{interface_path}: observation.joint_states 비어있음(분배할 그룹 없음)")
    return source_topic, groups


def main():
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    class JointStateSplitter(Node):
        """source JointState → 그룹별 select/reorder 재발행."""

        def __init__(self):
            super().__init__("joint_state_splitter")
            interface_path = self.declare_parameter(
                "interface_path", ""
            ).get_parameter_value().string_value
            if not interface_path:
                raise SystemExit("interface_path 파라미터 필수 (robot_interface.yaml 경로)")

            self.source_topic, self.groups = load_groups(interface_path)
            # 그룹별 publisher + 마지막 발행 시각(throttle 용)
            self.group_publishers = [
                (topic, joints, rate_hz,
                 self.create_publisher(JointState, topic, 10),
                 {"last_stamp": None})
                for topic, joints, rate_hz in self.groups
            ]
            self.subscription = self.create_subscription(
                JointState, self.source_topic, self._on_source, 10
            )
            self.forwarded_count = 0
            self.get_logger().info(
                f"splitter up: {self.source_topic} → "
                + ", ".join(f"{topic}({len(joints)})" for topic, joints, *_ in self.group_publishers)
            )

        def _on_source(self, source_msg: JointState):
            now_sec = self.get_clock().now().nanoseconds * 1e-9
            source_names = list(source_msg.name)
            source_pos = list(source_msg.position)
            source_vel = list(source_msg.velocity)

            for topic, joints, rate_hz, publisher, state in self.group_publishers:
                # throttle: rate_hz>0 이면 1/rate_hz 간격 미만은 skip
                if rate_hz > 0.0 and state["last_stamp"] is not None:
                    if (now_sec - state["last_stamp"]) < (1.0 / rate_hz):
                        continue

                indices = resolve_indices(source_names, joints)
                if indices is None:
                    continue  # 아직 전체 안 도착(이름 누락) — 다음 메시지 대기

                group_msg = JointState()
                group_msg.header.stamp = source_msg.header.stamp
                group_msg.name = list(joints)
                group_msg.position = reorder(source_pos, indices)
                group_msg.velocity = reorder(source_vel, indices)
                publisher.publish(group_msg)
                state["last_stamp"] = now_sec

            self.forwarded_count += 1
            if self.forwarded_count == 1 or self.forwarded_count % 200 == 0:
                self.get_logger().info(f"forwarded {self.forwarded_count} source messages")

    rclpy.init()
    splitter_node = JointStateSplitter()
    try:
        rclpy.spin(splitter_node)
    except KeyboardInterrupt:
        pass
    finally:
        splitter_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
