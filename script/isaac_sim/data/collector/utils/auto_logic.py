"""auto 모드의 Isaac 비의존 판정 helper."""


PRESS_DETECTED = "detected"
PRESS_TIMED_OUT = "timed_out"


def expected_hall_call_detected(
    state_name: str, accepted_hall_call, expected_role: str, expected_key: str
) -> bool:
    """FSM 전이와 실제 접수된 hall 버튼 identity가 모두 목표와 같은지 반환."""
    return (
        state_name != "PARKED"
        and accepted_hall_call == (expected_role, expected_key)
    )


def press_wait_outcome(detected: bool, elapsed_sec: float, timeout_sec: float):
    """press 대기 결과를 반환한다. 같은 tick이면 실제 감지를 timeout보다 우선한다."""
    if detected:
        return PRESS_DETECTED
    if elapsed_sec >= timeout_sec:
        return PRESS_TIMED_OUT
    return None


def post_press_pause_complete(elapsed_sec: float, delay_sec: float) -> bool:
    """성공 press 후 retreat 완료 시점부터 지정 simulation time이 지났는지 반환."""
    return elapsed_sec >= delay_sec
