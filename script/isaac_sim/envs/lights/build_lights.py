"""Standalone ceiling fixtures. No elevator/stub/collector modifications.

Local origin: centre of mounting face; geometry extends toward -Z. Units: metres.
Run with Isaac's python.sh or a Python environment containing pxr and PyYAML.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

ROOT = '/CeilingLight'
KINDS = ('round_downlight', 'square_panel', 'linear_bar', 'twin_tube')
REPO = Path(__file__).resolve().parents[4]


def _material(stage, name, color, metallic=0.0, emission=None, emission_strength=0.0):
    mat = UsdShade.Material.Define(stage, f'{ROOT}/Looks/{name}')
    shader = UsdShade.Shader.Define(stage, f'{mat.GetPath()}/Shader')
    shader.CreateImplementationSourceAttr('sourceAsset')
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    for key, typ, value in (
        ('diffuse_color_constant', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color)),
        ('metallic_constant', Sdf.ValueTypeNames.Float, metallic),
        ('reflection_roughness_constant', Sdf.ValueTypeNames.Float, 0.32),
        ('enable_emission', Sdf.ValueTypeNames.Bool, emission is not None),
        ('emissive_color', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*(emission or (1, 1, 1)))),
        ('emissive_intensity', Sdf.ValueTypeNames.Float, emission_strength),
    ):
        shader.CreateInput(key, typ).Set(value)
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    # A portable preview surface for USD tools without MDL support.
    preview = UsdShade.Shader.Define(stage, f'{mat.GetPath()}/Preview')
    preview.CreateIdAttr('UsdPreviewSurface')
    preview.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    preview.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    preview.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.32)
    preview.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(emission or (0, 0, 0))) * emission_strength)
    preview.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), 'surface')
    return mat


def _bind(shape, material, position):
    UsdGeom.Xformable(shape).AddTranslateOp().Set(Gf.Vec3d(*position))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    return shape


def _box(stage, name, size, position, material):
    shape = UsdGeom.Cube.Define(stage, f'{ROOT}/Geometry/{name}')
    shape.CreateSizeAttr(1.0)
    _bind(shape, material, position)
    UsdGeom.Xformable(shape).AddScaleOp().Set(Gf.Vec3d(*size))
    return shape


def _cylinder(stage, name, radius, height, position, material, axis='Z'):
    shape = UsdGeom.Cylinder.Define(stage, f'{ROOT}/Geometry/{name}')
    shape.CreateAxisAttr(axis)
    shape.CreateRadiusAttr(radius)
    shape.CreateHeightAttr(height)
    return _bind(shape, material, position)


def _rim(stage, outer, inner, top, bottom, material, segments=64):
    """Closed annulus; correctly wound faces, including the downward-facing rim."""
    points = []
    for z, radius in ((top, outer), (top, inner), (bottom, outer), (bottom, inner)):
        points.extend((radius * math.cos(i * 2 * math.pi / segments),
                       radius * math.sin(i * 2 * math.pi / segments), z)
                      for i in range(segments))
    faces = []
    n = segments
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((i, j, n+j, n+i),                     # top +Z
                      (2*n+i, 3*n+i, 3*n+j, 2*n+j),       # bottom -Z
                      (i, 2*n+i, 2*n+j, j),              # outside
                      (n+i, n+j, 3*n+j, 3*n+i)))          # inside
    mesh = UsdGeom.Mesh.Define(stage, f'{ROOT}/Geometry/Rim')
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateExtentAttr([Gf.Vec3f(-outer, -outer, bottom), Gf.Vec3f(outer, outer, top)])
    _bind(mesh, material, (0, 0, 0))


def build_fixture(kind, dimensions, lighting):
    """Return an in-memory stage; filesystem writes are only performed by main()."""
    if kind not in KINDS:
        raise ValueError(f'Unknown fixture: {kind}')
    w, l, d = (float(dimensions[k]) for k in ('width', 'length', 'depth'))
    if any(not math.isfinite(v) or v <= 0 for v in (w, l, d)):
        raise ValueError('Dimensions must be finite and positive')
    intensity = float(lighting['intensity'])
    exposure = float(lighting['exposure'])
    temperature = float(lighting['color_temperature'])
    emission = float(lighting['emissive_intensity'])
    color = tuple(float(v) for v in lighting['color'])
    if (len(color) != 3 or any(not math.isfinite(v) or v < 0 for v in color)
            or any(not math.isfinite(v) for v in (intensity, exposure, temperature, emission))
            or intensity < 0 or emission < 0 or not 1000 <= temperature <= 10000):
        raise ValueError('Invalid lighting values (temperature range: 1000–10000 K)')
    if kind == 'round_downlight' and not math.isclose(w, l):
        raise ValueError('Round downlight width must equal length')
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    root.SetCustomDataByKey('fixtureKind', kind)
    root.SetCustomDataByKey('mountingFace', 'local Z=0; fixture extends toward -Z')
    for name in ('Geometry', 'Looks', 'Lights'):
        UsdGeom.Scope.Define(stage, f'{ROOT}/{name}')
    temp_enabled = bool(lighting['enable_color_temperature'])
    whitepoint = UsdLux.BlackbodyTemperatureAsRgb(temperature) if temp_enabled else Gf.Vec3f(1)
    visible_color = tuple(color[i] * whitepoint[i] for i in range(3))
    housing = _material(stage, 'Housing', (0.7, 0.72, 0.74), metallic=0.25)
    trim = _material(stage, 'Trim', (0.18, 0.20, 0.22), metallic=0.7)
    diffuser = _material(stage, 'Diffuser', (0.8, 0.8, 0.8), emission=visible_color,
                         emission_strength=emission)
    emitters = []
    if kind == 'round_downlight':
        _cylinder(stage, 'Backplate', w/2, d*0.3, (0, 0, -d*0.15), housing)
        _rim(stage, w/2, w*0.39, -d*0.3, -d, housing)
        _cylinder(stage, 'Diffuser', w*0.385, d*0.06, (0, 0, -d*0.73), diffuser)
        light = UsdLux.DiskLight.Define(stage, f'{ROOT}/Lights/Emitter_01')
        light.CreateRadiusAttr(w*0.385)
        emitters.append((light, (0, 0, -d-0.001)))
    elif kind in ('square_panel', 'linear_bar'):
        _box(stage, 'Housing', (w, l, d*0.96), (0, 0, -d*0.48), housing)
        # Below the housing's bottom, avoiding coincident faces or shadow blockage.
        margin = min(w, l)*0.065
        fw, fl = w-2*margin, l-2*margin
        _box(stage, 'Diffuser', (fw, fl, d*0.04), (0, 0, -d*0.98), diffuser)
        light = UsdLux.RectLight.Define(stage, f'{ROOT}/Lights/Emitter_01')
        light.CreateWidthAttr(fw)
        light.CreateHeightAttr(fl)
        emitters.append((light, (0, 0, -d-0.001)))
    else:
        _box(stage, 'Backplate', (w, l, d*0.3), (0, 0, -d*0.15), housing)
        radius = min(d*0.25, l*0.09)
        center_z = -d + radius*1.2
        for i, y in enumerate((-l*0.26, l*0.26), 1):
            _cylinder(stage, f'Tube_{i:02}', radius, w*0.92, (0, y, center_z), diffuser, 'X')
            for suffix, x in (('Left', -w*0.47), ('Right', w*0.47)):
                _cylinder(stage, f'Cap_{i:02}_{suffix}', radius*1.2, w*0.04,
                          (x, y, center_z), trim, 'X')
            light = UsdLux.RectLight.Define(stage, f'{ROOT}/Lights/Emitter_{i:02}')
            light.CreateWidthAttr(w*0.92)
            light.CreateHeightAttr(radius*2)
            emitters.append((light, (0, y, -d-0.001)))
    for light, position in emitters:
        light.CreateIntensityAttr(intensity / len(emitters))
        light.CreateExposureAttr(exposure)
        light.CreateNormalizeAttr(True)
        light.CreateColorAttr(Gf.Vec3f(*color))
        light.CreateEnableColorTemperatureAttr(temp_enabled)
        light.CreateColorTemperatureAttr(temperature)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*position))
        UsdLux.ShadowAPI.Apply(light.GetPrim()).CreateShadowEnableAttr(True)
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('lights.yaml'))
    parser.add_argument('--output-dir', type=Path, default=REPO/'source/isaac_sim/assets/lights')
    parser.add_argument('--force', action='store_true', help='Explicitly allow replacing generated fixtures')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if set(config['fixtures']) != set(KINDS):
        parser.error('Config must define exactly the four supported fixtures')
    targets = [args.output_dir/f'{kind}.usda' for kind in KINDS]
    if not args.force and any(p.exists() for p in targets):
        parser.error('Output already exists; use another output directory or explicitly pass --force')
    stages = [build_fixture(kind, config['fixtures'][kind], config['lighting']) for kind in KINDS]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, stage in zip(targets, stages):
        if not stage.GetRootLayer().Export(str(path)):
            raise RuntimeError(f'Could not export {path}')
        print(path)


if __name__ == '__main__':
    main()
