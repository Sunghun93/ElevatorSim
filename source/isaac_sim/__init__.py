import os

# Root of the Isaac Sim Python package.
ISAAC_SIM_ROOT = os.path.dirname(os.path.abspath(__file__))

# Repository root, including when mounted at /workspace/frontier_simulation.
FRONTIER_SIMULATION_ROOT = os.path.abspath(os.path.join(ISAAC_SIM_ROOT, "..", ".."))

# Workspace src/ root (where sibling ROS2 packages live)
WS_SRC_ROOT = os.path.abspath(os.path.join(FRONTIER_SIMULATION_ROOT, ".."))
