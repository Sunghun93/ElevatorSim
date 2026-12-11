"""Rectangle hall-lantern builder for integrated, surface, and single layouts."""

from __future__ import annotations

from pathlib import Path
import sys

_HALL_LANTERN_DIR = str(Path(__file__).resolve().parent)
if _HALL_LANTERN_DIR not in sys.path:
    sys.path.insert(0, _HALL_LANTERN_DIR)
from lantern_common import (
    active_directions,
    author_on_color,
    backplate_thickness,
    create_box,
    create_lens_material,
    create_structure_material,
    nonnegative,
    positive,
    validate_contract,
)


def _validate(spec: dict, params: dict, variant: str | None) -> dict:
    layout, direction = validate_contract(params, 'rectangle', variant)
    location = f'hall_lantern.rectangle.{layout}'
    bp_t = backplate_thickness(spec)

    if layout == 'surface':
        width = positive(params, 'backplate_w', location)
        height = positive(params, 'backplate_h', location)
        depth = positive(params, 'lens_depth', location)
    else:
        width = positive(params, 'frame_w', location)
        height = positive(params, 'frame_h', location)
        frame_depth = positive(params, 'frame_depth', location)
        if frame_depth <= bp_t:
            raise ValueError(
                f'{location}.frame_depth must exceed backplate thickness')
        depth = frame_depth - bp_t

    lens_w = positive(params, 'lens_w', location)
    if lens_w >= width:
        raise ValueError(f'{location}.lens_w must be smaller than outer width')

    result = {
        'layout': layout,
        'direction': direction,
        'width': width,
        'height': height,
        'lens_w': lens_w,
        'lens_depth': depth,
        'backplate_t': bp_t,
    }
    if layout == 'integrated':
        lens_total_h = positive(params, 'lens_total_h', location)
        divider = nonnegative(params, 'lens_divider', location)
        if lens_total_h >= height or divider >= lens_total_h:
            raise ValueError(
                f'{location} lens_total_h/divider does not fit the frame')
        result.update({
            'frame_depth': positive(params, 'frame_depth', location),
            'lens_total_h': lens_total_h,
            'divider': divider,
            'lens_h': (lens_total_h - divider) / 2.0,
        })
    elif layout == 'surface':
        lens_h = positive(params, 'lens_h', location)
        gap = nonnegative(params, 'lens_gap', location)
        if 2.0 * lens_h + gap > height:
            raise ValueError(f'{location} dual lenses do not fit the backplate')
        result.update({'lens_h': lens_h, 'gap': gap})
    else:
        lens_h = positive(params, 'lens_h', location)
        if lens_h >= height:
            raise ValueError(f'{location}.lens_h must be smaller than frame_h')
        result.update({
            'frame_depth': positive(params, 'frame_depth', location),
            'lens_h': lens_h,
        })
    return result


def build(spec: dict, params: dict, out_path: Path,
          variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom

    values = _validate(spec, params, variant)
    layout = values['layout']
    direction = values['direction']
    width = values['width']
    height = values['height']
    bp_t = values['backplate_t']

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/hall_lantern')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, '/hall_lantern/looks')

    structure_mat = create_structure_material(stage, layout)
    lens_materials = {
        item: create_lens_material(stage, item)
        for item in active_directions(direction)
    }
    create_box(
        stage,
        '/hall_lantern/back_plate',
        translate=(0.0, bp_t / 2.0, 0.0),
        scale=(width, bp_t, height),
        material=structure_mat,
    )

    if layout in {'integrated', 'single'}:
        lens_h = values['lens_h']
        lens_span_h = values.get('lens_total_h', lens_h)
        frame_depth = values['frame_depth']
        border_x = (width - values['lens_w']) / 2.0
        border_z = (height - lens_span_h) / 2.0
        for name, x, z, sx, sz in (
            ('frame_top', 0.0, height / 2.0 - border_z / 2.0,
             width, border_z),
            ('frame_bottom', 0.0, -(height / 2.0 - border_z / 2.0),
             width, border_z),
            ('frame_left', -(width / 2.0 - border_x / 2.0), 0.0,
             border_x, lens_span_h),
            ('frame_right', width / 2.0 - border_x / 2.0, 0.0,
             border_x, lens_span_h),
        ):
            create_box(
                stage,
                f'/hall_lantern/{name}',
                translate=(x, frame_depth / 2.0, z),
                scale=(sx, frame_depth, sz),
                material=structure_mat,
            )
        if layout == 'integrated' and values['divider'] > 0.0:
            create_box(
                stage,
                '/hall_lantern/divider',
                translate=(0.0, frame_depth / 2.0, 0.0),
                scale=(values['lens_w'], frame_depth, values['divider']),
                material=structure_mat,
            )

    lens_y = bp_t + values['lens_depth'] / 2.0
    if layout == 'integrated':
        center_z = values['divider'] / 2.0 + values['lens_h'] / 2.0
        lens_z = {'up': center_z, 'down': -center_z}
    elif layout == 'surface':
        center_z = values['gap'] / 2.0 + values['lens_h'] / 2.0
        lens_z = {'up': center_z, 'down': -center_z}
    else:
        lens_z = {direction: 0.0}

    for item in active_directions(direction):
        lens = create_box(
            stage,
            f'/hall_lantern/{item}_lantern',
            translate=(0.0, lens_y, lens_z[item]),
            scale=(values['lens_w'], values['lens_depth'], values['lens_h']),
            material=lens_materials[item],
        )
        author_on_color(lens.GetPrim(), spec, item)

    stage.Save()
    return out_path


if __name__ == '__main__':
    raise SystemExit(
        'Use build_elevator.py so shape/layout/direction and colors are '
        'validated before authoring USD.')
