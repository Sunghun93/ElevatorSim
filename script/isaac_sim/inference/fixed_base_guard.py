"""Pure fixed-base odometry validation; never conceal base motion as zero twist."""
import math


def validate_fixed_root(state, reference_pose, tolerance=1e-4):
    if len(state) != 13 or not all(math.isfinite(v) for v in state):
        raise RuntimeError("fixed odometry requires finite 13D root state")
    if abs(sum(v*v for v in state[3:7]) - 1.0) > 1e-4:
        raise RuntimeError("invalid root quaternion")
    position_error = max(abs(a-b) for a,b in zip(state[:3], reference_pose[:3]))
    rotation_error = min(max(abs(a-sign*b) for a,b in zip(state[3:7],reference_pose[3:7]))
                         for sign in (-1,1))
    if max(position_error, rotation_error, max(abs(v) for v in state[7:])) > tolerance:
        raise RuntimeError("fixed-base contract violated: root pose/velocity changed")
    return list(state[:7])
