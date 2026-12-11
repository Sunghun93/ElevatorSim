"""Measured robot contract; pure geometry is importable without Isaac Sim.

Images are rendered in the same orientation as the robot's policy input.
The existing wrist transport rotation (90 CW) reconstructs the raw stream,
then the unchanged robot consumer rotates 270 CW exactly once.
"""
import hashlib
import json
import math
from pathlib import Path

PROFILE_PATH = Path(__file__).with_name('real_robot_20261004.json')
PROFILE = json.loads(PROFILE_PATH.read_text())
PROFILE_SHA256 = hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest()
INITIAL_POSITIONS = PROFILE['initial_positions']
JOINT_LIMITS = PROFILE['joint_limits']


def quaternion_product(a, b):
    """Hamilton product, xyzw order."""
    x, y, z, w = a
    X, Y, Z, W = b
    q = (w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
         w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z)
    length = math.sqrt(sum(v*v for v in q))
    return tuple(v/length for v in q)


def check_positions(names, values, tolerance=0.0):
    if len(names) != len(values) or len(set(names)) != len(names):
        raise ValueError('Joint names/values must have equal lengths and unique names')
    for name, value in zip(names, values):
        if name not in JOINT_LIMITS:
            continue
        limit = JOINT_LIMITS[name]
        if not math.isfinite(value) or not limit['lower']-tolerance <= value <= limit['upper']+tolerance:
            raise ValueError(f'{name}={value} outside real URDF [{limit["lower"]}, {limit["upper"]}]')


def camera_configs():
    result = {}
    for name, source in PROFILE['cameras'].items():
        width, height = source['width'], source['height']
        K, D = list(source['K']), list(source['D'])
        if source['rotation_deg'] == 270:
            # Raw pixel (u,v) -> (v, W-1-u), i.e. CCW 90 degrees.
            K = [K[4], 0., K[5], 0., K[0], width-1-K[2], 0., 0., 1.]
            D[2], D[3] = -D[3], D[2]
            width, height = height, width
            q = quaternion_product(source['color_xyzw'], (-.5, .5, -.5, .5))
            q = quaternion_product(q, (0., 0., math.sqrt(.5), math.sqrt(.5)))
        elif source['rotation_deg'] == 0:
            q = source['xyzw']
        else:
            raise ValueError('Unsupported calibration rotation')
        result[name] = dict(parent_link=source['parent_link'], prim_name=name,
                            resolution=(width, height), intrinsic_matrix=K, distortion=D,
                            offset_pos=tuple(source['xyz']), offset_rot=(q[3], *q[:3]),
                            convention='ros', clipping_range=(.05 if name == 'cam_head' else .01, 100.), focal_length=10.)
    return result


def configure_lens(prim, camera):
    """Apply renderer OpenCV model, including unequal fx/fy and off-centre cx/cy."""
    from pxr import Gf
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("omni.usd.schema.omni_lens_distortion")
    if not prim.ApplyAPI('OmniLensDistortionOpenCvPinholeAPI'):
        raise RuntimeError('Renderer lacks OpenCV pinhole support; refusing approximate calibration')
    prim.GetAttribute('omni:lensdistortion:model').Set('opencvPinhole')
    K = camera['intrinsic_matrix']
    attrs = dict(fx=K[0], fy=K[4], cx=K[2], cy=K[5], imageSize=Gf.Vec2i(*camera['resolution']))
    attrs.update({name: 0.0 for name in ('k1','k2','p1','p2','k3','k4','k5','k6','s1','s2','s3','s4')})
    attrs.update(zip(('k1', 'k2', 'p1', 'p2', 'k3'), camera['distortion']))
    for name, value in attrs.items():
        attr = prim.GetAttribute('omni:lensdistortion:opencvPinhole:'+name)
        if not attr or not attr.Set(value):
            raise RuntimeError('Unable to author lens parameter: '+name)


def configure_spawned_robot(stage, robot_path, cameras):
    """Author actual URDF limits before PhysX initializes; no source USD mutation."""
    from pxr import Usd, UsdPhysics, Sdf
    found = set()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
        name = prim.GetName()
        if name not in JOINT_LIMITS:
            continue
        limit = JOINT_LIMITS[name]
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint, scale = UsdPhysics.RevoluteJoint(prim), 180./math.pi
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            joint, scale = UsdPhysics.PrismaticJoint(prim), 1.
        else:
            continue
        joint.GetLowerLimitAttr().Set(limit['lower']*scale)
        joint.GetUpperLimitAttr().Set(limit['upper']*scale)
        prim.AddAppliedSchema('PhysxJointAPI')
        prim.CreateAttribute('physxJoint:maxJointVelocity', Sdf.ValueTypeNames.Float).Set(limit['velocity']*scale)
        found.add(name)
    missing = set(JOINT_LIMITS)-found
    if missing:
        raise ValueError('Missing measured joints in USD: '+str(sorted(missing)))
    check_positions(list(INITIAL_POSITIONS), list(INITIAL_POSITIONS.values()))
    for name, config in cameras.items():
        path = f'{robot_path}/{config["parent_link"]}/{name}'
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            configure_lens(prim, config)


check_positions(list(INITIAL_POSITIONS), list(INITIAL_POSITIONS.values()))


def validate_collection_contract(run):
    """Reject stale collection YAML rather than collecting at an old home pose."""
    if run.mode != 'auto':
        return
    auto = run.auto
    home = auto.upper_body_home
    if home is None:
        raise ValueError('Measured robot profile requires auto.upper_body_home')
    configured = dict(zip(home.joint_names, home.joint_positions))
    if configured != INITIAL_POSITIONS:
        raise ValueError('Collection home does not match real_robot_20261004; update the collection YAML')
    check_positions(list(configured), list(configured.values()))
    for name, value in zip(auto.motion.home_joint_names, auto.motion.home_joint_positions):
        if name not in INITIAL_POSITIONS or abs(value-INITIAL_POSITIONS[name]) > 1e-9:
            raise ValueError('Motion home differs from measured robot profile: '+name)
    for name in ('left_observation', 'head_observation'):
        observation = getattr(auto, name, None)
        if observation is not None and observation.enabled:
            raise ValueError(name+' must remain disabled for the measured initial-pose profile')
