#!/usr/bin/env python3
"""image_republisher.py — V2b: Isaac raw Image → JPEG CompressedImage 재발행.

Isaac ROS2CameraHelper 는 raw `sensor_msgs/Image` 만 낼 수 있고(5.1 compressed=H.264 뿐),
GR00T RobotClient 는 `sensor_msgs/CompressedImage` 를 `cv2.imdecode`(JPEG/PNG) 로 디코드한다.
→ 이 노드가 각 카메라의 raw(`/isaac/<name>/image_raw`)를 JPEG CompressedImage 로 인코드해
robot_interface.yaml 의 GR00T 토픽(`/camera/.../compressed`)으로 재발행한다.
(relay·joint_state_splitter 와 같은 어댑터 계층 — Isaac=raw, py3.12 노드가 contract 로 변환.)

색상: Isaac 은 RGB(encoding=rgb8). RobotClient 는 imdecode→BGR 후 BGR2RGB 한다. 라운드트립이
원본 RGB 와 맞으려면 **BGR 로 인코드**해야 하므로 rgb8 입력은 채널을 뒤집어 imencode 한다.

WHERE THIS RUNS: rclpy + cv2 가 있는 py3.12 환경. Isaac 컨테이너 `/usr/bin/python3.12` 로 실행 가능
(rclpy 확인됨; cv2 없으면 GR00T 컨테이너 등에서 실행). transport=Zenoh → 호스트 rmw_zenohd 라우터.

실행:
    python3 image_republisher.py --ros-args -p interface_path:=<.../robot_interface.yaml>
        [-p jpeg_quality:=90]
"""

import sys


def isaac_raw_topic(camera_name: str) -> str:
    """Isaac 가 raw 를 내는 중간 토픽 규약 — test_camera_multi_ros2_publish.py 와 **일치해야 함**."""
    return f"/isaac/{camera_name}/image_raw"


def load_cameras(interface_path, *, include_rotation=False):
    """robot_interface.yaml → [(name, raw_in_topic, compressed_out_topic), ...].

    splitter.load_groups 와 같은 standalone yaml 읽기(config_loader 비의존). out=GR00T 구독 토픽
    (encoding!=compressed 인 항목은 republish 불필요 → 제외).
    include_rotation=True adds the configured clockwise rotation as a fourth tuple field."""
    import yaml
    with open(interface_path) as file_handle:
        data = yaml.safe_load(file_handle) or {}
    observation = data.get("observation") or {}
    cameras = []
    for entry in (observation.get("cameras") or []):
        if str(entry.get("encoding", "compressed")).lower() != "compressed":
            continue
        name = entry["name"]
        rotation = entry.get("transport_rotation_deg", 0)
        if type(rotation) is not int or rotation not in (0, 90, 180, 270):
            raise ValueError(f"{name}: transport_rotation_deg must be 0/90/180/270")
        camera = (name, isaac_raw_topic(name), entry["topic"])
        cameras.append(camera + (rotation,) if include_rotation else camera)
    if not cameras:
        raise ValueError(f"{interface_path}: observation.cameras 에 compressed 카메라 없음")
    return cameras


def image_to_bgr(image_msg, rotation_deg=0):
    """Decode raw ROS Image including row stride; optional clockwise transport rotation."""
    import numpy as np
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    if image_msg.encoding not in channels:
        raise ValueError(f"unsupported encoding: {image_msg.encoding}")
    n = channels[image_msg.encoding]
    width_bytes = image_msg.width * n
    if image_msg.step < width_bytes:
        raise ValueError("Image.step is shorter than a pixel row")
    rows = np.frombuffer(bytes(image_msg.data), dtype=np.uint8).reshape(image_msg.height, image_msg.step)
    array = rows[:, :width_bytes].reshape(image_msg.height, image_msg.width, n)
    if n == 1:
        array = np.repeat(array, 3, axis=2)
    else:
        array = array[:, :, :3]  # Drop alpha before RGB→BGR.
        if image_msg.encoding in ("rgb8", "rgba8"):
            array = array[:, :, ::-1]
    if rotation_deg not in (0, 90, 180, 270):
        raise ValueError("transport rotation must be 0/90/180/270")
    return np.ascontiguousarray(np.rot90(array, k=-(rotation_deg // 90)))


def main():
    import cv2
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image, CompressedImage

    class ImageRepublisher(Node):
        """raw Image → JPEG CompressedImage 재발행(카메라별)."""

        def __init__(self):
            super().__init__("image_republisher")
            interface_path = self.declare_parameter(
                "interface_path", "").get_parameter_value().string_value
            if not interface_path:
                raise SystemExit("interface_path 파라미터 필수 (robot_interface.yaml 경로)")
            self.jpeg_quality = int(self.declare_parameter(
                "jpeg_quality", 90).get_parameter_value().integer_value)

            self.cameras = load_cameras(interface_path, include_rotation=True)
            self.republish_count = 0
            for name, raw_in_topic, compressed_out_topic, rotation in self.cameras:
                publisher = self.create_publisher(CompressedImage, compressed_out_topic, 10)
                self.create_subscription(
                    Image, raw_in_topic,
                    lambda msg, pub=publisher, cam=name, rot=rotation: self._on_image(msg, pub, cam, rot),
                    10,
                )
            self.get_logger().info(
                "republisher up (jpeg q%d): " % self.jpeg_quality
                + ", ".join(f"{n}: {raw}→{out} rotate={rot}" for n, raw, out, rot in self.cameras))

        def _on_image(self, image_msg: Image, publisher, camera_name: str, rotation_deg: int):
            try:
                array = image_to_bgr(image_msg, rotation_deg)
                ok, encoded = cv2.imencode(
                    ".jpg", array, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if not ok:
                    self.get_logger().warning(f"{camera_name}: imencode 실패 — skip", once=True)
                    return
                compressed = CompressedImage()
                compressed.header = image_msg.header
                # image_transport 규약 형식: "<raw_enc>; <codec> compressed <jpeg_enc>".
                # RobotClient(GR00T)는 cv2.imdecode 로 바이트만 보고 format 은 무시하지만,
                # web_video_server(manager 카메라뷰)의 compressed_image_transport 디코더는
                # 이 형식을 파싱해야 mjpeg 재인코딩이 된다. 우리는 BGR 로 imencode 하므로 bgr8.
                # (단순 "jpeg" 이면 디코더가 못 읽어 manager 미리보기가 빈 화면.)
                compressed.format = "bgr8; jpeg compressed bgr8"
                compressed.data = encoded.tobytes()
                publisher.publish(compressed)
                self.republish_count += 1
                if self.republish_count == 1 or self.republish_count % 300 == 0:
                    self.get_logger().info(f"republished {self.republish_count} frames")
            except Exception as error:
                self.get_logger().warning(f"{camera_name}: republish 실패 — {error}", once=True)

    rclpy.init()
    node = ImageRepublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
