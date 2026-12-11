"""Pure target selection for one physical elevator head-observation asset."""
from __future__ import annotations


def select_head_observation_target(
    *,
    indicator_path,
    hall_lantern_path,
    target="auto",
    priority=("indicator", "hall_lantern"),
):
    """Return ``(kind, path)`` for one target, never a combined ROI."""
    candidates = {
        "indicator": indicator_path,
        "hall_lantern": hall_lantern_path,
    }
    if target in candidates:
        path = candidates[target]
        return (target, path) if path is not None else None
    if target != "auto":
        raise ValueError(
            f"head observation target은 auto|indicator|hall_lantern: {target}"
        )
    for kind in priority:
        if kind not in candidates:
            raise ValueError(f"알 수 없는 head observation priority: {kind}")
        if candidates[kind] is not None:
            return kind, candidates[kind]
    return None
