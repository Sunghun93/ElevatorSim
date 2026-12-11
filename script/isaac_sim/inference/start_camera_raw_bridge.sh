#!/usr/bin/env bash
# start_camera_raw_bridge.sh — sim 추론용 카메라 미리보기 보정 (manager Web UI).
#
# WHY: manager 의 카메라뷰는 web_video_server(:8085)에서 mjpeg 를 받는데, 그 mjpeg
#   스트리머는 RAW base 토픽(예: /zed/zed_node/left/image_rect_color)을 구독한다. 실제 로봇은
#   realsense 가 RAW 를 직접 내지만, sim 은 image_republisher 가 CompressedImage 만 낸다
#   → RAW 가 없어 카메라 미리보기가 빈 화면. (추론 자체는 GR00T 가 compressed 를 직접 받아 정상.)
# WHAT: robot_interface.yaml 의 compressed 카메라마다 compressed→raw image_transport
#   republish 를 physical_ai_server **안에서** 띄워 RAW base 토픽을 만들어준다(로컬 디코드라
#   Zenoh 대역폭 안 늘림). fire-and-forget: docker exec -d 라 터미널 점유 없음.
# NOTE: sim 전용. 실제 로봇은 불필요(realsense 가 raw 발행).
#
# Usage:
#   start_camera_raw_bridge.sh [start|stop|status]   # 기본 start
#   CONTAINER=physical_ai_server INTERFACE=/path/to/robot_interface.yaml start_camera_raw_bridge.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# 컨테이너 / interface 는 env 로 덮어쓰기 가능 (config over flags).
CONTAINER="${CONTAINER:-physical_ai_server}"
INTERFACE="${INTERFACE:-${REPO_ROOT}/source/isaac_sim/robot/ffw_sg2/robot_interface.yaml}"
NODE_PREFIX="rp_"
REPUBLISH_MATCH="image_transport republish"   # pkill -f 매칭 (image_republisher.py 와 안 겹침)

# robot_interface.yaml 의 observation.cameras 에서 compressed 토픽만 추출(주석 제외 —
# 라인이 `topic:` 으로 시작하고 /compressed 로 끝나는 것만). 로봇/카메라 수에 비종속.
extract_compressed_topics() {
    grep -E '^[[:space:]]*topic:[[:space:]]*/.*/compressed[[:space:]]*$' "${INTERFACE}" \
        | grep -oE '/[^[:space:]]+/compressed' \
        | sort -u
}

container_running() {
    docker ps --format '{{.Names}}' | grep -q "^${CONTAINER}$"
}

cmd_stop() {
    echo "[stop] ${CONTAINER} 안의 카메라 raw republish 종료..."
    docker exec "${CONTAINER}" pkill -f "${REPUBLISH_MATCH}" 2>/dev/null || true
    echo "  완료."
}

cmd_status() {
    docker exec "${CONTAINER}" bash -c 'source /opt/ros/jazzy/setup.bash 2>/dev/null
        echo "[status] republish 노드:"; ros2 node list 2>/dev/null | grep "/'"${NODE_PREFIX}"'" || echo "  (없음)"'
}

cmd_start() {
    if ! container_running; then
        echo "[ERROR] 컨테이너 '${CONTAINER}' 가 떠 있지 않음. 먼저 physical_ai_tools 를 start 하세요." >&2
        exit 1
    fi
    if [[ ! -f "${INTERFACE}" ]]; then
        echo "[ERROR] robot_interface.yaml 없음: ${INTERFACE}" >&2
        exit 1
    fi

    mapfile -t topics < <(extract_compressed_topics)
    if [[ ${#topics[@]} -eq 0 ]]; then
        echo "[ERROR] ${INTERFACE} 에서 compressed 카메라 토픽을 못 찾음." >&2
        exit 1
    fi

    # 멱등성: 기존 republish 정리 후 재기동 (중복 노드 방지).
    cmd_stop

    echo "[start] ${#topics[@]}개 카메라 compressed→raw republish (${CONTAINER} 안, detached)..."
    for topic in "${topics[@]}"; do
        local base node
        base="${topic%/compressed}"                                  # /compressed 제거 = RAW base
        node="${NODE_PREFIX}$(echo "${base}" | tr '/' '_' | sed 's/^_//')"
        docker exec -d "${CONTAINER}" bash -c \
            "source /opt/ros/jazzy/setup.bash && exec ros2 run image_transport republish \
             --ros-args -p in_transport:=compressed -p out_transport:=raw \
             -r __node:=${node} -r in/compressed:=${topic} -r out:=${base}"
        echo "  + ${node}: ${topic} -> ${base}"
    done
    echo "[done] 끝. Web UI 새로고침하면 카메라가 뜹니다. (종료: $0 stop)"
}

case "${1:-start}" in
    start)  cmd_start  ;;
    stop)   cmd_stop   ;;
    status) cmd_status ;;
    *) echo "Usage: $0 [start|stop|status]"; exit 1 ;;
esac
