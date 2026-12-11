"""Opt-in button face adapter; bindings are authored only during scene setup."""
import math
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from material_factory import make_button_led_material


def _rounded_rectangle(coords, x0, x1, z0, z1):
    """Validate a constant-radius rounded rectangle, not arbitrary bevels."""
    w, h = x1-x0, z1-z0
    tol = min(w, h)*.002
    cx, cz = (x0+x1)/2, (z0+z1)/2
    edge = [(abs(p[0]-cx), abs(p[2]-cz)) for p in coords
            if math.hypot((p[0]-cx)*2/w, (p[2]-cz)*2/h) > .1]
    top = [x for x,z in edge if abs(z-h/2) < min(w,h)*1e-6]
    side = [z for x,z in edge if abs(x-w/2) < min(w,h)*1e-6]
    if not top or not side or len(edge) < 12:
        return False
    rx, rz = w/2-max(top), h/2-max(side)
    radius = (rx+rz)/2
    if not tol < radius < min(w,h)/2 or abs(rx-rz) > tol:
        return False
    return all(abs(math.hypot(max(x-(w/2-radius),0),
                              max(z-(h/2-radius),0))-radius) < tol for x,z in edge)


def face_geometry(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim or prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Subset):
        raise ValueError(f'appearance requires a writable symbol face subset: {path}')
    mesh = UsdGeom.Mesh(prim.GetParent())
    if not mesh:
        raise ValueError(f'appearance subset has no mesh: {path}')
    points = mesh.GetPointsAttr().Get()
    counts, indices = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
    if not uv or uv.GetInterpolation() != 'faceVarying':
        raise ValueError(f'unsupported button UV layout: {path}')
    uvs = uv.ComputeFlattened()
    selected = set(UsdGeom.Subset(prim).GetIndicesAttr().Get())
    vertices, face_uv, pairs = set(), [], []
    offset = 0
    for face, count in enumerate(counts):
        if face in selected:
            vertices.update(indices[offset:offset+count])
            face_uv.extend(uvs[offset:offset+count])
            pairs.extend((points[indices[i]],uvs[i]) for i in range(offset,offset+count))
        offset += count
    if not vertices or len(uvs) != len(indices):
        raise ValueError(f'incomplete symbol UV/face data: {path}')
    coords = [points[i] for i in vertices]
    x0, x1 = min(p[0] for p in coords), max(p[0] for p in coords)
    z0, z1 = min(p[2] for p in coords), max(p[2] for p in coords)
    w, h = x1-x0, z1-z0
    if w <= 0 or h <= 0 or max(p[1] for p in coords)-min(p[1] for p in coords) > 1e-5:
        raise ValueError(f'unsupported symbol face plane: {path}')
    normalized = [((p[0]-(x0+x1)/2)*2/w, (p[2]-(z0+z1)/2)*2/h) for p in coords]
    boundary = [(x,z) for x,z in normalized if math.hypot(x,z) > .1]
    if len(boundary) >= 8 and all(abs(math.hypot(x,z)-1) < .02 for x,z in boundary):
        shape = 'circle'
    elif all(abs(max(abs(x),abs(z))-1) < .02 for x,z in boundary):
        shape = 'square'
    elif _rounded_rectangle(coords, x0, x1, z0, z1):
        shape = 'rounded_rectangle'
    else:
        raise ValueError(f'unknown symbol face shape: {path}')
    if any(min(v[i] for v in face_uv) < -.01 or max(v[i] for v in face_uv) > 1.01
           or max(v[i] for v in face_uv)-min(v[i] for v in face_uv) < .95 for i in (0,1)):
        raise ValueError(f'non-normalized button UVs: {path}')
    if any(abs(uv[0]-(p[0]-x0)/w) > .02 or abs(uv[1]-(p[2]-z0)/h) > .02 for p,uv in pairs):
        raise ValueError(f'unsupported button UV orientation/warp: {path}')
    matrix = UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    aspect = matrix.TransformDir(Gf.Vec3d(w,0,0)).GetLength()/matrix.TransformDir(Gf.Vec3d(0,0,h)).GetLength()
    return shape, round(aspect, 4)


class ButtonAppearance:
    def __init__(self, stage, target, material_path, root):
        self.root = Path(root)
        self.target = target
        prim = stage.GetPrimAtPath(target)
        source = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        preserved = {}
        if source:
            surface = source.ComputeSurfaceSource()[0]
            if surface and surface.GetIdAttr().Get() == 'UsdPreviewSurface':
                for name in ('roughness', 'metallic', 'ior', 'specularColor', 'useSpecularWorkflow', 'clearcoat', 'clearcoatRoughness'):
                    inp = surface.GetInput(name)
                    if inp:
                        if inp.HasConnectedSource():
                            raise ValueError(f'unsupported connected finish {target}: {name}')
                        preserved[name] = (inp.GetTypeName(), inp.Get())
                if any(surface.GetInput(n) and surface.GetInput(n).HasConnectedSource() for n in ('normal','displacement','opacity')):
                    raise ValueError(f'unsupported connected button surface: {target}')
            else:
                raise ValueError(f'unsupported authored button shader: {target}')
        # Reuse the established face UV correction, but separate base and emission.
        self.material = make_button_led_material(stage, material_path, '')
        shader = UsdShade.Shader.Get(stage, material_path+'/Shader')
        for name, (type_name, value) in preserved.items():
            if value is not None:
                shader.CreateInput(name, type_name).Set(value)
        self.base = UsdShade.Shader.Get(stage, material_path+'/Tex')
        self.base.GetInput('scale').Set(Gf.Vec4f(1))
        self.base.GetInput('bias').Set(Gf.Vec4f(0))
        self.base.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        # This adapter owns its base/emission pair. The factory also provides a
        # separate BaseTex for generic LEDs, which must not replace this base.
        shader.GetInput('diffuseColor').ConnectToSource(self.base.ConnectableAPI(), 'rgb')
        self.emission = UsdShade.Shader.Define(stage, material_path+'/Emission')
        self.emission.CreateIdAttr('UsdUVTexture')
        for name in ('wrapS','wrapT'):
            self.emission.CreateInput(name, Sdf.ValueTypeNames.Token).Set('clamp')
        uv = UsdShade.Shader.Get(stage, material_path+'/UVXform')
        self.emission.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        self.emission.CreateInput('file', Sdf.ValueTypeNames.Asset)
        self.emission.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw')
        self.emission.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0))
        self.emission.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        shader.GetInput('emissiveColor').ConnectToSource(self.emission.ConnectableAPI(),'rgb')
        self.metallic = shader.CreateInput('metallic', Sdf.ValueTypeNames.Float)
        self.roughness = shader.CreateInput('roughness', Sdf.ValueTypeNames.Float)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.material)
        self.selection = None

    def apply(self, selection):
        self.selection = selection
        # Keep square glyphs square in physical space on a rectangular face.
        # Both texture samplers already share this U-flipped transform.
        aspect = selection.get('glyph_fit_aspect', 1.)
        sx, sy = max(aspect, 1.), max(1./aspect, 1.)
        uv = UsdShade.Shader.Get(self.material.GetPrim().GetStage(),
                                 str(self.material.GetPath())+'/UVXform')
        uv.GetInput('scale').Set(Gf.Vec2f(-sx, sy))
        uv.GetInput('translation').Set(Gf.Vec2f((1+sx)/2, (1-sy)/2))
        for sampler in (self.base, self.emission):
            for axis in ('wrapS', 'wrapT'):
                sampler.GetInput(axis).Set('black' if 'glyph_fit_aspect' in selection else 'clamp')
        # Tint only the non-emissive background; keep white glyphs white.
        background = selection.get('background_rgb', [0., 0., 0.])
        self.base.GetInput('scale').Set(Gf.Vec4f(*(1. - c for c in background), 1.))
        self.base.GetInput('bias').Set(Gf.Vec4f(*background, 0.))
        self.base.GetInput('file').Set(Sdf.AssetPath(str(self.root/selection['base']['path'])))
        self.emission.GetInput('file').Set(Sdf.AssetPath(str(self.root/selection['emission']['path'])))
        self.metallic.Set(float(selection['metallic']))
        self.roughness.Set(float(selection['roughness']))
        self.set(False)

    def set(self, on):
        if self.selection is None:
            return
        glow = 5.0 if on else (0.6 if self.selection['legacy'] and not self.selection.get('independent_led') else 0.)
        color = self.selection['led']
        self.emission.GetInput('scale').Set(Gf.Vec4f(*(c*glow for c in color),1.))
