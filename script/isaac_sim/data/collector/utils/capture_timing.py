"""카메라 sensor time과 HDF5 다운샘플 gate의 순서를 고정하는 순수 helper."""


def advance_cameras_and_check_due(
    cameras, sim_dt: float, *, recording: bool, step: int, record_every: int
) -> bool:
    """모든 카메라 시간을 한 simulation step 전진시키고 append 필요 여부를 반환.

    Isaac Lab SensorBase는 ``update(dt)``로 전달된 시간만 내부 timestamp에 더한다.
    따라서 recording/capture gate와 무관하게 이 함수가 매 simulation step 호출되어야 한다.
    """
    for camera in cameras:
        camera.update(sim_dt)
    return bool(recording and step % record_every == 0)
