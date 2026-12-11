#!/usr/bin/env python3
"""Isaac-only leader bridge and sole articulation command owner for teleop."""
from pathlib import Path
import secrets
import sys
import time

from isaacsim.core.utils.extensions import enable_extension
enable_extension('omni.graph')
import omni.graph.core as og
import torch

from leader_control import CommandState, JOINTS, SIDES, swerve_targets

GRAPH = '/World/ROS2LeaderControl'


class LeaderRuntime:
    def __init__(self, session):
        self.session = session
        self.robot = session.robot
        self.spec = session.run.leader
        self.state = CommandState(self.spec, secrets.randbelow(2**48)+1)
        names = list(self.robot.joint_names)
        self.upper_ids = [names.index(n) for n in JOINTS]
        self.lift_id = names.index("lift_joint")
        self.steer_ids = [names.index(f'{s}_wheel_steer') for s in SIDES] if self.spec.mobile else []
        self.drive_ids = [names.index(f'{s}_wheel_drive') for s in SIDES] if self.spec.mobile else []
        limits = self.robot.data.joint_pos_limits[0].cpu().tolist()
        self.limits = {name: tuple(limits[index]) for name, index in zip(JOINTS, self.upper_ids)}
        if self.spec.mobile and self.robot.is_fixed_base:
            raise RuntimeError('Leader mobile requires a floating articulation')
        self.upper = self.robot.data.joint_pos[0, self.upper_ids].cpu().tolist()
        self._build_graph()
        self.reset()

    def _build_graph(self):
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.ros2.bridge')
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'inference'))
        from isaac_ros2_graph import build_jointstate_publish_graph, find_articulation_root
        build_jointstate_publish_graph('/World/ROS2LeaderState', self.session.stage,
            find_articulation_root(self.session.stage, '/World/Robot'),
            self.spec.state_topic, self.session.args.domain_id)
        nodes = [('Tick', 'omni.graph.action.OnPlaybackTick'),
                 ('Context', 'isaacsim.ros2.bridge.ROS2Context'),
                 ('Command', 'isaacsim.ros2.bridge.ROS2Subscriber'),
                 ('Session', 'isaacsim.ros2.bridge.ROS2Publisher')]
        values = [('Context.inputs:domain_id', self.session.args.domain_id)]
        connections = []
        for name, topic in [('Command', self.spec.command_topic), ('Session', self.spec.session_topic)]:
            values += [(f'{name}.inputs:messagePackage', 'std_msgs'),
                       (f'{name}.inputs:messageSubfolder', 'msg'),
                       (f'{name}.inputs:messageName', 'Float64MultiArray'),
                       (f'{name}.inputs:topicName', topic),
                       (f'{name}.inputs:queueSize', 1)]
            connections += [('Tick.outputs:tick', f'{name}.inputs:execIn'),
                            ('Context.outputs:context', f'{name}.inputs:context')]
        og.Controller.edit({'graph_path': GRAPH, 'evaluator_name': 'execution'}, {
            og.Controller.Keys.CREATE_NODES: nodes,
            og.Controller.Keys.SET_VALUES: values,
            og.Controller.Keys.CONNECT: connections,
        })

    def reset(self):
        self.state.reset(secrets.randbelow(2**48)+1)
        self.last_step_at = time.monotonic()
        measured = self.robot.data.joint_pos[0, self.upper_ids].cpu().tolist()
        self.upper = [max(self.limits[n][0], min(self.limits[n][1], v)) for n, v in zip(JOINTS, measured)]
        og.Controller.attribute(GRAPH+'/Session.inputs:data').set([float(self.state.session)])
        self.session.live_mobile_command = (0.0, 0.0, 0.0)
        self.steer_targets = self.robot.data.joint_pos[0, self.steer_ids].cpu().tolist()
        if self.drive_ids:
            self.robot.set_joint_velocity_target(self._tensor([0.0]*3), joint_ids=self.drive_ids)
        self._compensate_lift_gravity()
        self.robot.write_data_to_sim()

    def _compensate_lift_gravity(self):
        if not self.spec.mobile:
            return  # Fixed-base configuration disables gravity.
        # Mini leader jogs relative to measured position by at most 1 cm.
        # Position PD alone cannot lift the payload with that small error.
        # Floating-base generalized forces start with six root coordinates;
        # apply only the lift component, leaving chassis/arms under gravity.
        forces = self.robot.root_physx_view.get_gravity_compensation_forces()
        offset = 0 if self.robot.is_fixed_base else 6
        effort = forces[:, offset + self.lift_id:offset + self.lift_id + 1]
        if not torch.isfinite(effort).all():
            raise RuntimeError("Non-finite lift gravity compensation")
        self.robot.set_joint_effort_target(effort, joint_ids=[self.lift_id])

    def _tensor(self, values):
        return torch.tensor([values], device=self.robot.device, dtype=torch.float32)

    def step(self):
        now = time.monotonic()
        if now-self.last_step_at >= self.spec.timeout:
            # A paused/stalled simulator must not consume an old queued packet
            # as a freshly received command when it starts stepping again.
            self.reset()
        self.last_step_at = now
        packet = og.Controller.attribute(GRAPH+'/Command.outputs:data').get()
        if packet is not None:
            self.state.receive(list(packet), now)
        dt = self.session.sim_dt
        self.upper = self.state.upper_targets(self.upper, self.limits, dt, now)
        self.robot.set_joint_position_target(self._tensor(self.upper), joint_ids=self.upper_ids)
        if self.spec.mobile:
            twist = self.state.mobile_target(dt, now)
            current = self.robot.data.joint_pos[0, self.steer_ids].cpu().tolist()
            angles, speeds = swerve_targets(twist, current, dt, self.spec.steering_speed,
                                            self.spec.alignment_tolerance, self.steer_targets)
            self.steer_targets = angles
            self.robot.set_joint_position_target(self._tensor(angles), joint_ids=self.steer_ids)
            self.robot.set_joint_velocity_target(self._tensor(speeds), joint_ids=self.drive_ids)
            self.session.live_mobile_command = tuple(twist if any(speeds) else [0.0]*3)
        self._compensate_lift_gravity()
        # This mode has no competing OmniGraph ArticulationController.
        self.robot.write_data_to_sim()
