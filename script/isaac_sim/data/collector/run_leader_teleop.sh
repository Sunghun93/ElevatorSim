#!/usr/bin/env bash
# sim: Isaac Python environment; bridge: ROS system Python; bridge-docker: host.
set -euo pipefail
collector_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_zenoh_cpp}"
action="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  sim)
    export LD_LIBRARY_PATH="/opt/ros/jazzy/opt/zenoh_cpp_vendor/lib:/opt/ros/jazzy/lib/x86_64-linux-gnu:/opt/ros/jazzy/lib:${LD_LIBRARY_PATH:-}"
    isaac_python="${ISAAC_PYTHON:-/isaac-sim/python.sh}"
    exec "$isaac_python" "$collector_dir/run_multifloor_interactive.py" \
      --mode teleop --domain-id "$ROS_DOMAIN_ID" "$@"
    ;;
  bridge)
    exec "${ROS_PYTHON:-/usr/bin/python3}" "$collector_dir/bridge/leader_teleop_adapter.py" "$@"
    ;;
  bridge-docker)
    repo_dir="$(cd "$collector_dir/../../../.." && pwd)"
    exec docker run --rm --network host --ipc host \
      -e ROS_DOMAIN_ID -e RMW_IMPLEMENTATION \
      -v "$repo_dir:/workspace/frontier_simulation:ro" \
      --entrypoint bash "${LEADER_ROS_IMAGE:-robotis/ai-worker:2.2.7}" -c \
      'source /opt/ros/jazzy/setup.bash; exec /usr/bin/python3 /workspace/frontier_simulation/script/isaac_sim/data/collector/bridge/leader_teleop_adapter.py "$@"' \
      leader-bridge "$@"
    ;;
  *)
    echo "Usage: $0 {sim|bridge|bridge-docker} [--config PATH] [runner options]" >&2
    exit 2
    ;;
esac
