"""Pure-Python indicator symbol validation and runtime texture helpers.

This module intentionally has no USD/Isaac imports so the display contract can
be tested on the host. The idle texture lives in a process-private temporary
directory; source assets are never modified.
"""

from __future__ import annotations

import atexit
import re
import shutil
import tempfile
from pathlib import Path

from PIL import Image, UnidentifiedImageError


_FLOOR_LABEL_RE = re.compile(r"^[A-Za-z0-9]+$")
_STYLE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class IndicatorTextureError(ValueError):
    """Indicator configuration or symbol asset contract violation."""


def validate_indicator_config(floors, floor_styles, arrow_variants):
    """Validate path-safe labels and non-empty randomization pools."""
    normalized_floors = [str(value) for value in floors]
    normalized_styles = [str(value) for value in floor_styles]

    errors = []
    if not normalized_floors:
        errors.append("floor list must not be empty")
    for floor in normalized_floors:
        if not _FLOOR_LABEL_RE.fullmatch(floor):
            errors.append(f"invalid floor label: {floor!r}")

    if not normalized_styles:
        errors.append("floor_styles must not be empty")
    for style in normalized_styles:
        if not _STYLE_RE.fullmatch(style):
            errors.append(f"invalid floor style: {style!r}")

    normalized_variants = []
    if not arrow_variants:
        errors.append("arrow_variants must not be empty")
    for variant in arrow_variants:
        if isinstance(variant, bool) or not isinstance(variant, int) or variant <= 0:
            errors.append(f"arrow variant must be a positive integer: {variant!r}")
        else:
            normalized_variants.append(int(variant))

    if errors:
        raise IndicatorTextureError("invalid indicator config:\n- " + "\n- ".join(errors))
    return normalized_floors, normalized_styles, normalized_variants


def _validate_image(path: Path, errors: list[str]):
    if not path.is_file():
        errors.append(f"missing: {path}")
        return
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.mode not in ("RGB", "RGBA"):
                errors.append(f"unsupported mode {image.mode}: {path}")
            if image.width <= 0 or image.height <= 0:
                errors.append(f"invalid resolution {image.size}: {path}")
    except (OSError, UnidentifiedImageError) as error:
        errors.append(f"invalid PNG {path}: {error}")


def validate_symbol_coverage(
    symbol_dir,
    *,
    floors,
    floor_styles,
    arrow_variants,
    arrow_frames=("whole",),
    require_floor=True,
    require_arrow=True,
):
    """Validate every symbol combination the controller can actually select."""
    normalized_floors, normalized_styles, normalized_variants = (
        validate_indicator_config(floors, floor_styles, arrow_variants)
    )
    root = Path(symbol_dir)
    errors: list[str] = []

    if require_floor:
        for floor in normalized_floors:
            for style in normalized_styles:
                _validate_image(
                    root
                    / "indicator"
                    / "floor"
                    / floor
                    / f"floor_{floor}_{style}.png",
                    errors,
                )
    if require_arrow:
        for direction in ("up", "down"):
            for frame in arrow_frames:
                if not _STYLE_RE.fullmatch(str(frame)):
                    errors.append(f"invalid arrow frame: {frame!r}")
                    continue
                for variant in normalized_variants:
                    _validate_image(
                        root
                        / "indicator"
                        / "arrow"
                        / direction
                        / str(frame)
                        / f"{frame}_{direction}_{variant}.png",
                        errors,
                    )

    if errors:
        raise IndicatorTextureError(
            "indicator symbol coverage validation failed:\n- " + "\n- ".join(errors)
        )


class IndicatorTextureCache:
    """Own the generated black texture used by idle direction screens."""

    def __init__(self, cache_dir=None):
        if cache_dir is None:
            self.cache_dir = Path(tempfile.mkdtemp(prefix="frontier_indicator_"))
            self._owns_directory = True
            atexit.register(self.close)
        else:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._owns_directory = False
        self._black_texture: Path | None = None

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.close()

    def close(self):
        if self._owns_directory:
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            self._owns_directory = False

    def black_texture(self) -> Path:
        if self._black_texture is None:
            output = self.cache_dir / "idle_black.png"
            Image.new("RGB", (32, 32), (0, 0, 0)).save(output)
            self._black_texture = output
        return self._black_texture
