import os

# Root of this python package: frontier_simulation/source/isaac_sim
ISAAC_SIM_ROOT = os.path.dirname(os.path.abspath(__file__))

# Root of the frontier_simulation package: frontier_simulation/
FRONTIER_SIMULATION_ROOT = os.path.abspath(os.path.join(ISAAC_SIM_ROOT, "..", ".."))

# Workspace src/ root (where sibling ROS2 packages live)
WS_SRC_ROOT = os.path.abspath(os.path.join(FRONTIER_SIMULATION_ROOT, ".."))

# Path to the frontier_description package (sibling, contains urdf/meshes/usd)
FRONTIER_DESCRIPTION_DIR = os.environ.get(
    "FRONTIER_DESCRIPTION_DIR",
    os.path.join(WS_SRC_ROOT, "frontier_description"),
)
