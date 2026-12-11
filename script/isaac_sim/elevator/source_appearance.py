"""Private copies of authored materials; only emission changes when a button lights."""
from pxr import Gf, Sdf, Usd, UsdShade


def clone_bound_material(stage, prim_path, material_path):
    prim = stage.GetPrimAtPath(prim_path)
    source = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not source:
        return None
    flattened = stage.Flatten()
    stage.DefinePrim(Sdf.Path(material_path).GetParentPath(), 'Scope')
    Sdf.CopySpec(flattened, source.GetPath(), stage.GetRootLayer(), material_path)
    material = UsdShade.Material.Get(stage, material_path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    return material


class SourceEmission:
    def __init__(self, material):
        self.inputs = []
        for prim in Usd.PrimRange(material.GetPrim()):
            if prim.GetTypeName() != 'Shader':
                continue
            shader = UsdShade.Shader(prim)
            if shader.GetIdAttr().Get() == 'UsdPreviewSurface':
                specs = [('emissiveColor', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(5))]
            elif prim.GetAttribute('info:mdl:sourceAsset:subIdentifier').Get() == 'OmniPBR':
                specs = [('enable_emission', Sdf.ValueTypeNames.Bool, True),
                         ('emissive_color', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1)),
                         ('emissive_intensity', Sdf.ValueTypeNames.Float, 5.0)]
            else:
                continue
            for name, type_name, on in specs:
                inp = shader.CreateInput(name, type_name).GetAttr()
                self.inputs.append((inp, inp.Get(), inp.GetConnections(), on))

    def set(self, on):
        for attr, original, connections, lit in self.inputs:
            attr.ClearConnections()
            if on:
                attr.Set(lit)
            else:
                if original is None:
                    attr.Clear()
                else:
                    attr.Set(original)
                if connections:
                    attr.SetConnections(connections)
