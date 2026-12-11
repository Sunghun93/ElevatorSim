#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_DIR="${SCRIPT_DIR}"
DATA_DIR="${REPO_ROOT}/docker-data/isaac_sim"
COLLECTION_DIR="/mnt/data/elevator/HDF5"
PROJECT_NAME="isim"
CONTAINER_NAME="isaac-sim"
# Keep this in sync with `image:` in docker-compose.yml.
IMAGE_NAME="robotis/frontier-isaac-sim-custom:0.1.0-amd64"

# Propagate the host user's uid/gid into compose so files written inside the
# container (under the bind-mounted source tree and docker-data/) end up owned
# by the host user. Compose reads these from the environment via `${USER_UID}`
# / `${USER_GID}` in docker-compose.yml.
export USER_UID="${USER_UID:-$(id -u)}"
export USER_GID="${USER_GID:-$(id -g)}"

# ─── Helpers ───

print_help() {
    cat <<EOF
Usage: $0 <command> [options]

Commands:
  setup                Check prerequisites, create dirs, and pull Docker image (build fallback)
  start <mode>         Start container in one of four modes (mode is required):
      --local          Local X11 environment, idle entrypoint (run sim/lab manually inside)
      --local-sim      Local X11 environment + auto-launch Isaac Sim GUI
      --remote         WebRTC environment, idle entrypoint (run sim/lab manually inside)
      --remote-sim     WebRTC environment + auto-launch Isaac Sim (streaming)
  enter                Open interactive shell in running container
  stop                 Stop and remove container
  logs                 Follow container logs
  remove               Remove container, image, and named volumes

EOF
}

check_prerequisites() {
    echo "[1/2] Checking prerequisites..."

    if ! command -v docker &>/dev/null; then
        echo "  [ERROR] Docker not found. Install Docker >= 24.0"
        exit 1
    fi
    echo "  -> Docker: $(docker --version)"

    if ! docker info 2>/dev/null | grep -q "Runtimes.*nvidia"; then
        if ! command -v nvidia-container-toolkit &>/dev/null && \
           ! dpkg -l nvidia-container-toolkit &>/dev/null 2>&1; then
            echo "  [WARN] NVIDIA Container Toolkit not detected."
            echo "         Install: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
        fi
    fi

    if command -v nvidia-smi &>/dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true)
        if [[ -n "${GPU_INFO}" ]]; then
            echo "  -> GPU: ${GPU_INFO}"
        else
            echo "  [WARN] nvidia-smi found but no GPU detected"
        fi
    else
        echo "  [WARN] nvidia-smi not found"
    fi
}

create_data_dirs() {
    echo "[2/2] Creating data directories..."
    # Fail before compose rather than silently collecting onto the system disk.
    if ! mountpoint -q /mnt/data; then
        echo "  [ERROR] /mnt/data must be mounted before starting the collector container."
        exit 1
    fi
    mkdir -p "${COLLECTION_DIR}"
    if [[ ! -w "${COLLECTION_DIR}" ]]; then
        echo "  [ERROR] Collection directory is not writable: ${COLLECTION_DIR}"
        exit 1
    fi
    # home/, cache/kit/, and cache/data/ back the container's HOME, Kit shader
    # cache, and Kit user-data dir respectively. Pre-creating them on the host
    # ensures they're owned by the host user (uid 1000) so the uid-1000
    # container can write into them.
    SUBDIRS=(urdf_generated output home cache/kit cache/data)
    for dir in "${SUBDIRS[@]}"; do
        mkdir -p "${DATA_DIR}/${dir}"
    done
    echo "  -> ${DATA_DIR}/ created"
}

# ─── Commands ───

cmd_setup() {
    echo "=== Isaac Sim Docker Setup ==="
    check_prerequisites
    create_data_dirs
    echo ""
    echo "=== Building image ==="
    cd "${COMPOSE_DIR}"
    docker compose -p "${PROJECT_NAME}" build
    echo "  -> Built image locally."
    echo "=== Setup complete ==="
}

prepare_local_x11() {
    if ! command -v xhost &>/dev/null; then
        echo "  [WARN] xhost not found. Install x11-xserver-utils to grant display access."
    else
        # Container now runs as uid 1000 (same as host user). Authorising the
        # local user via SI:localuser is sufficient — no need to grant `root`
        # any X access.
        xhost +SI:localuser:"$(id -un)" >/dev/null 2>&1 || true
        echo "  -> Granted X11 access for local user $(id -un) (container uid 1000)."
    fi
    if [[ -z "${DISPLAY:-}" ]]; then
        echo "  [ERROR] \$DISPLAY is not set. Run from a graphical session (or 'export DISPLAY=:0')."
        exit 1
    fi
}

# rmw_zenoh needs exactly ONE router on the host for discovery. Historically it
# was started inside frontier_robot's leader container; running it here instead
# (the isaac-sim container is network_mode: host, so the router serves the whole
# host graph) means frontier_robot no longer has to be up just to host the router
# — e.g. inference / pure-sim work then needs no frontier_robot at all.
# Idempotent: skips if a router is already running in the container.
ensure_zenoh_router() {
    echo "  -> Ensuring Zenoh router (rmw_zenohd) inside ${CONTAINER_NAME}..."
    local tries=0
    until docker exec "${CONTAINER_NAME}" true 2>/dev/null; do
        tries=$((tries + 1))
        if [[ ${tries} -ge 20 ]]; then
            echo "  [WARN] ${CONTAINER_NAME} not ready for exec — start the router manually:"
            echo "         docker exec -d ${CONTAINER_NAME} bash -c 'source /opt/ros/jazzy/setup.bash && /usr/bin/python3.12 /opt/ros/jazzy/bin/ros2 run rmw_zenoh_cpp rmw_zenohd'"
            return 0
        fi
        sleep 0.5
    done
    # ros2 CLI must run under system py3.12 — the container's default `python` is
    # Isaac's bundled 3.11, whose ABI breaks jazzy rclpy. Non-interactive exec
    # does not auto-source jazzy (that block is gated on $PS1), so source it here.
    # NOTE: guard with `pgrep -x` (exact process NAME), not `-f` — `-f` scans the
    # whole command line and would self-match this very `bash -c '... rmw_zenohd'`
    # wrapper, exiting before ever starting the router. The running router's comm
    # is `rmw_zenohd` (ros2 run exec's the binary), so `-x` matches it correctly.
    docker exec -d "${CONTAINER_NAME}" bash -c '
        source /opt/ros/jazzy/setup.bash
        pgrep -x rmw_zenohd >/dev/null 2>&1 && exit 0
        exec /usr/bin/python3.12 /opt/ros/jazzy/bin/ros2 run rmw_zenoh_cpp rmw_zenohd \
            >/tmp/rmw_zenohd.log 2>&1
    '
    echo "  -> Zenoh router started (log: docker exec ${CONTAINER_NAME} cat /tmp/rmw_zenohd.log)."
    echo "     NOTE: keep the router in ONE place — do NOT also run rmw_zenohd in frontier_leader_sim."
}

cmd_start() {
    local mode=""
    for arg in "$@"; do
        case "$arg" in
            --local)      mode="local"      ;;
            --local-sim)  mode="local-sim"  ;;
            --remote)     mode="remote"     ;;
            --remote-sim) mode="remote-sim" ;;
            *) echo "[ERROR] Unknown option: $arg"; print_help; exit 1 ;;
        esac
    done

    if [[ -z "${mode}" ]]; then
        echo "[ERROR] start requires a mode flag (--local, --local-sim, --remote, --remote-sim)."
        print_help
        exit 1
    fi

    # Ensure data dirs exist
    create_data_dirs

    cd "${COMPOSE_DIR}"

    case "${mode}" in
        local)
            echo "=== Starting container: local X11 environment (idle) ==="
            prepare_local_x11
            docker compose \
                -f docker-compose.yml -f docker-compose.local.yml \
                -p "${PROJECT_NAME}" up -d
            echo ""
            echo "=== Container ready (local, no sim) ==="
            echo "  DISPLAY: ${DISPLAY}"
            echo "  Enter:  $0 enter"
            echo "  Inside: /isaac-sim/python.sh <your_isaaclab_script>.py    # GUI window will appear"
            echo "  Stop:   $0 stop"
            ;;
        local-sim)
            echo "=== Starting Isaac Sim: local X11 GUI ==="
            prepare_local_x11
            docker compose \
                -f docker-compose.yml -f docker-compose.local.yml -f docker-compose.local-sim.yml \
                -p "${PROJECT_NAME}" up -d
            echo ""
            echo "=== Isaac Sim is starting (local GUI) ==="
            echo "  DISPLAY: ${DISPLAY}"
            echo "  Logs:   $0 logs"
            echo "  Stop:   $0 stop"
            echo ""
            echo "  NOTE: First launch may take several minutes (shader compilation)."
            ;;
        remote)
            echo "=== Starting container: remote WebRTC environment (idle) ==="
            docker compose \
                -f docker-compose.yml -f docker-compose.remote.yml \
                -p "${PROJECT_NAME}" up -d
            SERVER_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
            SERVER_IP=${SERVER_IP:-localhost}
            echo ""
            echo "=== Container ready (remote, no sim) ==="
            echo "  Server IP: ${SERVER_IP}"
            echo "  Enter:  $0 enter"
            echo "  Inside: /isaac-sim/python.sh <your_isaaclab_script>.py    # WebRTC client connects to ${SERVER_IP}"
            echo "  Stop:   $0 stop"
            ;;
        remote-sim)
            echo "=== Starting Isaac Sim: WebRTC streaming ==="
            docker compose \
                -f docker-compose.yml -f docker-compose.remote.yml -f docker-compose.remote-sim.yml \
                -p "${PROJECT_NAME}" up -d
            SERVER_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
            SERVER_IP=${SERVER_IP:-localhost}
            echo ""
            echo "=== Isaac Sim is starting (streaming) ==="
            echo "  Server IP: ${SERVER_IP}"
            echo "  Connect via WebRTC Streaming Client → enter server IP above"
            echo "  Logs:   $0 logs"
            echo "  Stop:   $0 stop"
            echo ""
            echo "  NOTE: First launch may take several minutes (shader compilation)."
            ;;
    esac

    # Auto-start the Zenoh router in the container (replaces the manual
    # `ros2 run rmw_zenoh_cpp rmw_zenohd` that used to run in frontier_leader_sim).
    ensure_zenoh_router
}

cmd_enter() {
    if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo "[ERROR] Container '${CONTAINER_NAME}' is not running."
        echo "  Start it first: $0 start"
        exit 1
    fi
    docker exec -it "${CONTAINER_NAME}" bash
}

cmd_stop() {
    echo "=== Stopping Isaac Sim ==="
    cd "${COMPOSE_DIR}"
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
    docker compose -p "${PROJECT_NAME}" down
    echo "=== Isaac Sim stopped ==="
}

cmd_logs() {
    cd "${COMPOSE_DIR}"
    docker compose -p "${PROJECT_NAME}" logs -f isaac-sim
}

cmd_clean() {
    read -rp "This will remove the container, image, and the on-host cache dirs (${DATA_DIR}/home, ${DATA_DIR}/cache). Continue? [y/N] " confirm
    if [[ "${confirm}" != "y" && "${confirm}" != "Y" ]]; then
        echo "Aborted."
        exit 0
    fi
    cd "${COMPOSE_DIR}"
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
    docker compose -p "${PROJECT_NAME}" down
    docker rmi "${IMAGE_NAME}" 2>/dev/null || true
    # Caches now live as host bind mounts (uid 1000 owned), not docker named
    # volumes, so clean them directly.
    rm -rf "${DATA_DIR}/home" "${DATA_DIR}/cache"
    echo "=== Cleaned ==="
}

# ─── Main ───

COMMAND="${1:-}"
shift || true

case "${COMMAND}" in
    setup)  cmd_setup ;;
    start)  cmd_start "$@" ;;
    enter)  cmd_enter ;;
    stop)   cmd_stop ;;
    logs)   cmd_logs ;;
    remove)  cmd_clean ;;
    -h|--help|"") print_help ;;
    *)
        echo "[ERROR] Unknown command: ${COMMAND}"
        print_help
        exit 1
        ;;
esac
