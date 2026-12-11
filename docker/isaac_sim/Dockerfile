ARG BASE_IMAGE=nvcr.io/nvidia/isaac-sim
ARG BASE_TAG=5.1.0
FROM ${BASE_IMAGE}:${BASE_TAG}

USER root

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# System ROS 2 Jazzy + rmw_zenoh: Isaac's bundled bridge ships only DDS RMWs, so a
# system ROS 2 lets the C++ bridge speak Zenoh and join frontier_robot's graph
# (rmw_zenoh_cpp, ROS_DOMAIN_ID=30). The C++ bridge only dlopens the RMW .so; the
# standalone rclpy adapters (relay, joint_state_splitter, image_republisher) run under
# /usr/bin/python3.12 (Jazzy's rclpy). See PLAN_ros2_controller_bridge.md §6.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends curl ca-certificates gnupg \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu noble main" \
         > /etc/apt/sources.list.d/ros2.list \
    && apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
         ros-jazzy-ros-base \
         ros-jazzy-rmw-zenoh-cpp \
         ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# Append jazzy/lib to the loader path so the C++ bridge dlopens rmw_zenoh without a
# per-run LD_LIBRARY_PATH. Appended, not prepended: Isaac's libs keep precedence.
ENV LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/opt/ros/jazzy/lib

# Auto-source ROS 2 Jazzy for INTERACTIVE shells only, so `ros2` CLI works on
# `docker.sh enter`. /etc/bash.bashrc is read only by interactive non-login bash;
# the idle/sim entrypoints (`bash -c`) and /isaac-sim/python.sh never source it,
# so Isaac's Python 3.11 env stays clean. Zenoh env comes from docker-compose.
RUN printf '%s\n' \
        '' \
        '# Frontier: ROS 2 Jazzy for interactive shells (see Dockerfile).' \
        'if [ -n "$PS1" ] && [ -f /opt/ros/jazzy/setup.bash ]; then' \
        '    source /opt/ros/jazzy/setup.bash' \
        'fi' \
    >> /etc/bash.bashrc

# Isaac Lab + Python packages via Isaac Sim's bundled Python (3.11). h5py: 에피소드 HDF5 저장.
RUN /isaac-sim/python.sh -m pip install --no-cache-dir \
    "isaaclab==2.3.2.post1" \
    "open3d==0.18.0" \
    "trimesh==4.6.8" \
    "xatlas==0.0.9" \
    "opencv-python==4.10.0.84" \
    "h5py==3.16.0"

# Make the RTX LiDAR config dir writable so uid 1000 can install custom profiles
# at runtime. extscache is baked into the image, so this must happen at build time.
RUN d=$(ls -d /isaac-sim/extscache/omni.sensors.nv.common-*/data/lidar 2>/dev/null | head -1) \
    && if [ -n "$d" ]; then chmod 0777 "$d"; echo "lidar config dir opened: $d"; \
       else echo "[WARN] lidar config dir not found at build time"; fi

# Make `python`/`pip` resolve to Isaac's bundled Python via /usr/local/bin (ahead of
# /usr/bin on PATH). Exec wrappers, NOT symlinks: python.sh resolves its env script
# relative to the invocation path, so a symlink would make it look in the wrong dir.
RUN printf '#!/bin/bash\nexec /isaac-sim/python.sh "$@"\n' > /usr/local/bin/python \
    && printf '#!/bin/bash\nexec /isaac-sim/python.sh -m pip "$@"\n' > /usr/local/bin/pip \
    && cp /usr/local/bin/python /usr/local/bin/python3 \
    && cp /usr/local/bin/pip /usr/local/bin/pip3 \
    && chmod +x /usr/local/bin/python /usr/local/bin/python3 /usr/local/bin/pip /usr/local/bin/pip3

# cv2 + numpy for /usr/bin/python3.12 (image_republisher.py JPEG encoding). The
# Isaac-bundled opencv above is on 3.11 and invisible to 3.12. Last layer on purpose:
# keeps the expensive ROS/isaaclab layers cached on rebuild.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends python3-opencv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/frontier_simulation/script/isaac_sim