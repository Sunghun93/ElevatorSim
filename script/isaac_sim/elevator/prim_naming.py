"""prim_naming — prim 경로/이름 파싱 헬퍼 (순수 로직, pxr 무관·단위테스트 대상).

런타임 조립(Phase 3b)에서 hall 컴포넌트는 floor-비종속 이름(`up_btn` 등)을 갖고,
floor 는 조상 placement scope `floor_<N>` 에서 파생된다. 단일 baked 자산은
leaf 이름에 floor 가 baked(`floor_5_up_btn`) 되어 있어 두 방식을 모두 지원한다.
"""

import re

# whole-segment 앵커 — floor id 는 언더스코어 없음(P/B1/1~9)이라
# baked leaf `floor_5_up_btn`(언더스코어 포함)와 구분된다.
_RE_FLOOR_SCOPE = re.compile(r"^floor_([A-Za-z0-9]+)$")


def floor_from_ancestors(path: str):
    """경로 세그먼트 중 `floor_<N>` scope 의 floor 토큰을 반환 (최내곽 우선).

    예: "/World/Env/floor_5/panel/up_btn" → "5".
        "/World/Env/cabin/cabin_indicator/screen_combined" → None.
    """
    for segment in reversed(path.strip("/").split("/")):
        match = _RE_FLOOR_SCOPE.match(segment)
        if match:
            return match.group(1)
    return None


def parent_name(path: str) -> str:
    """경로의 부모 prim 이름 ('/a/b/c' → 'b')."""
    parts = path.strip("/").split("/")
    return parts[-2] if len(parts) >= 2 else ""
