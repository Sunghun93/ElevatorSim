"""Control explicitly selected, manually placed light fixtures from composed baselines."""
from copy import deepcopy
from fnmatch import fnmatchcase
import math
import colorsys
import hashlib
import json
import random
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade
from source_appearance import clone_bound_material


class LightController:
    def __init__(self, stage, policy, material_root):
        self.stage, self.policy = stage, policy
        self.fixtures = {}
        self.baseline = {}
        self.groups = {}
        self.locations = {}
        if policy['mode'] == 'original':
            return
        # Kit's bundled USD may predate Stage.GetCompositionErrors.
        get_errors = getattr(stage, 'GetCompositionErrors', None)
        errors = (get_errors() if get_errors is not None else
                  [error for prim in stage.TraverseAll()
                   for error in prim.GetPrimIndex().localErrors])
        if errors:
            raise ValueError(f'lights require a fully resolved stage: {errors}')
        if 'groups' in policy:
            # Discover every group before cloning materials, so overlap is an error
            # rather than order-dependent rebinding.
            claimed = {}
            for name, child in sorted(policy['groups'].items()):
                if child['mode'] == 'original':
                    continue
                for path in self._discover(stage, child):
                    if path in claimed:
                        raise ValueError(f'light target overlap: {path} ({claimed[path]}, {name})')
                    claimed[path] = name
            for name, child in sorted(policy['groups'].items()):
                ctl = LightController(stage, child, f'{material_root}/{name}')
                self.groups[name] = ctl
                self.fixtures.update(ctl.fixtures)
                self.baseline.update(ctl.baseline)
            return
        roots = self._discover(stage, policy)
        for path in roots:
            parts = path.split('/')
            # Stable per-floor location; generic scenes use the matched root.
            if len(parts) > 5 and parts[3].startswith('floor_') and parts[4] in ('facade', 'env'):
                self.locations[path] = '/'.join(parts[:5])
            elif path.startswith('/World/Env/cabin/'):
                self.locations[path] = '/World/Env/cabin'
            else:
                self.locations[path] = path
        for prim in stage.TraverseAll():
            if (any(fnmatchcase(str(prim.GetPath()), pattern) for pattern in policy['targets'])
                    and prim.HasPayload() and not prim.IsLoaded()):
                raise ValueError(f'unloaded light target: {prim.GetPath()}')
        for index, path in enumerate(roots):
            root = stage.GetPrimAtPath(path)
            if root.IsInstanceProxy() or root.IsInstance() or not root.IsLoaded():
                raise ValueError(f'light fixture is not writable/loaded: {path}')
            emitters = []
            for p in Usd.PrimRange(root):
                if p.HasAPI(UsdLux.LightAPI):
                    if p.GetTypeName() not in ('RectLight', 'DiskLight', 'SphereLight', 'CylinderLight', 'DistantLight', 'DomeLight'):
                        raise ValueError(f'unsupported fixture emitter: {p.GetPath()}')
                    api = UsdLux.LightAPI(p)
                    attrs = dict(intensity=api.GetIntensityAttr(), exposure=api.GetExposureAttr(),
                                 color=api.GetColorAttr(), kelvin=api.GetColorTemperatureAttr(),
                                 use_kelvin=api.GetEnableColorTemperatureAttr())
                    values = {k:(list(a.Get()) if k == 'color' else a.Get()) for k,a in attrs.items()}
                    if (any(v is None for v in values.values())
                            or not all(math.isfinite(float(v)) for k,v in values.items() if k not in ('color','use_kelvin'))
                            or any(not math.isfinite(float(v)) or v < 0 for v in values['color'])
                            or values['intensity'] < 0):
                        raise ValueError(f'invalid light baseline: {p.GetPath()}')
                    if any(a.GetConnections() or a.GetNumTimeSamples() for a in attrs.values()):
                        raise ValueError(f'connected/animated light inputs unsupported: {p.GetPath()}')
                    emitters.append((str(p.GetPath()), attrs, values))
            diffusers = []
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Gprim):
                    bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                    if bound and str(bound.GetPath()) == path + '/Looks/Diffuser':
                        diffusers.append(prim)
            is_fixture = bool(root.GetCustomDataByKey('fixtureKind'))
            if not is_fixture:
                # Legacy fixtures: pair an emitter with emissive sibling geometry.
                # Never traverse an entire cabin and accidentally recolor buttons.
                parent = root.GetParent()
                siblings = list(parent.GetChildren())
                if sum(p.HasAPI(UsdLux.LightAPI) for p in siblings) == 1:
                    for sibling in siblings:
                        if not sibling.IsA(UsdGeom.Gprim):
                            continue
                        material = UsdShade.MaterialBindingAPI(sibling).ComputeBoundMaterial()[0]
                        if material and any(UsdShade.Shader(p).GetInput(n) for p in Usd.PrimRange(material.GetPrim())
                                            if p.IsA(UsdShade.Shader) for n in ('emissiveColor', 'emissive_color')):
                            diffusers.append(sibling)
            if not emitters or (is_fixture and not diffusers):
                raise ValueError(f'fixture needs emitters and bound diffuser geometry: {path}')
            emission = []
            for j, prim in enumerate(diffusers):
                material = clone_bound_material(stage, str(prim.GetPath()), f'{material_root}/Light_{index}_{j}')
                if not material:
                    raise ValueError(f'unbound light diffuser: {prim.GetPath()}')
                found = set()
                for child in Usd.PrimRange(material.GetPrim()):
                    shader = UsdShade.Shader(child)
                    if not shader:
                        continue
                    for name in ('emissive_intensity','emissive_color','emissiveColor'):
                        inp = shader.GetInput(name)
                        if inp:
                            if inp.HasConnectedSource():
                                raise ValueError(f'connected diffuser input: {child.GetPath()} {name}')
                            value = inp.Get()
                            if value is None:
                                raise ValueError(f'missing diffuser baseline: {child.GetPath()} {name}')
                            emission.append((inp, name, value))
                            found.add(name)
                if is_fixture and ('emissiveColor' not in found or not {'emissive_intensity','emissive_color'} <= found):
                    raise ValueError(f'diffuser needs OmniPBR and Preview emission: {prim.GetPath()}')
            self.fixtures[path] = (emitters, emission)
            self.baseline[path] = dict(emitters={p:v for p,_,v in emitters},
                                       diffuser={str(i.GetAttr().GetPath()):float(v) if n == 'emissive_intensity' else list(v) for i,n,v in emission})
        if not self.fixtures:
            return
        if policy['mode'] == 'random' and not any(v['intensity'] > 0 for b in self.baseline.values() for v in b['emitters'].values()):
            raise ValueError('light randomization cannot change zero-output fixtures')

    @staticmethod
    def _discover(stage, policy):
        """Discover existing lights; absent or empty location scopes are optional."""
        roots = {}
        for pattern in policy['targets']:
            for prim in stage.Traverse():
                path = str(prim.GetPath())
                if not fnmatchcase(path, pattern):
                    continue
                if prim.HasPayload() and not prim.IsLoaded():
                    raise ValueError(f'unloaded light target: {path}')
                for child in Usd.PrimRange(prim):
                    if child.HasPayload() and not child.IsLoaded():
                        raise ValueError(f'unloaded light target: {child.GetPath()}')
                    if not (child.GetCustomDataByKey('fixtureKind') or child.HasAPI(UsdLux.LightAPI)):
                        continue
                    # An emitter inside a tagged fixture belongs to that fixture.
                    ancestor = child.GetParent()
                    while ancestor and not ancestor.IsPseudoRoot():
                        if ancestor.GetCustomDataByKey('fixtureKind'):
                            child = ancestor
                            break
                        ancestor = ancestor.GetParent()
                    roots[str(child.GetPath())] = child
        return sorted(roots)

    @staticmethod
    def _seed(seed, key):
        return int.from_bytes(hashlib.sha256(json.dumps([seed, key]).encode()).digest()[:8], 'big')

    def _sample_values(self, rng):
        p = self.policy
        result = dict(multiplier=rng.uniform(*p['brightness']))
        if 'kelvin' in p:
            result['kelvin'] = rng.uniform(*p['kelvin'])
        elif 'rgb' in p:
            result['rgb'] = list(rng.choice(p['rgb']))
        elif 'rgb_range' in p:
            result['rgb'] = [rng.uniform(*p['rgb_range'][k]) for k in ('r', 'g', 'b')]
        elif 'hsv' in p:
            h, sat, val = [rng.uniform(*p['hsv'][k]) for k in ('h', 's', 'v')]
            result['hsv'] = [h, sat, val]
            srgb = colorsys.hsv_to_rgb((h % 360) / 360, sat, val)
            # HSV is specified in familiar display colors; USD uses linear RGB.
            result['rgb'] = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in srgb]
        return result

    def sample(self, rng):
        if self.groups:
            seed = rng.getrandbits(64)
            return dict(schema_version=2, group_seeds={name: self._seed(seed, name) for name in self.groups}, groups={
                name: ctl.sample(random.Random(self._seed(seed, name)))
                for name, ctl in sorted(self.groups.items())})
        if not self.fixtures:
            return None
        if 'sampling' in self.policy:
            seed = rng.getrandbits(64)
            locations = {path: path if self.policy['sampling'] == 'fixture' else self.locations[path]
                         for path in self.fixtures}
            values = {}
            for key in sorted(set(locations.values())):
                local_seed = self._seed(seed, key)
                values[key] = dict(seed=local_seed, **self._sample_values(random.Random(local_seed)))
            return dict(schema_version=2, sampling=self.policy['sampling'],
                        locations=locations, selections=values, baseline=deepcopy(self.baseline))
        # Keep legacy single-policy sampling and snapshot shape unchanged.
        return dict(**self._sample_values(rng), baseline=deepcopy(self.baseline))

    def apply(self, selection):
        if selection is None:
            return
        if self.groups:
            for name, ctl in self.groups.items():
                ctl.apply(selection['groups'][name])
            return
        if 'selections' in selection:
            for path, key in selection['locations'].items():
                self._apply_values(selection['selections'][key], [self.fixtures[path]])
        else:
            self._apply_values(selection, self.fixtures.values())
        selection['applied'] = self._applied_values()

    def _apply_values(self, selection, fixtures):
        multiplier = selection['multiplier']
        rgb = selection.get('rgb')
        if 'kelvin' in selection:
            rgb = list(UsdLux.BlackbodyTemperatureAsRgb(selection['kelvin']))
        for emitters, emission in fixtures:
            for _, attrs, base in emitters:
                attrs['intensity'].Set(base['intensity'] * multiplier)
                attrs['exposure'].Set(base['exposure'])
                attrs['color'].Set(Gf.Vec3f(1) if 'kelvin' in selection else Gf.Vec3f(*(rgb or base['color'])))
                attrs['use_kelvin'].Set(True if 'kelvin' in selection else False if rgb is not None else base['use_kelvin'])
                attrs['kelvin'].Set(selection.get('kelvin', base['kelvin']))
            for inp, name, base in emission:
                if name == 'emissive_intensity':
                    inp.Set(float(base) * multiplier)
                elif name == 'emissiveColor':
                    # Preserve baseline luminance when applying a new chromaticity.
                    inp.Set(Gf.Vec3f(*(c*max(base)*multiplier for c in rgb)) if rgb is not None else base*multiplier)
                else:
                    inp.Set(Gf.Vec3f(*rgb) if rgb is not None else base)

    def _applied_values(self):
        return {
            root: dict(emitters={path: {k:list(a.Get()) if k == 'color' else a.Get() for k,a in attrs.items()}
                                 for path,attrs,_ in emitters},
                       diffuser={str(i.GetAttr().GetPath()):float(i.Get()) if n == 'emissive_intensity' else list(i.Get())
                                 for i,n,_ in emission})
            for root,(emitters,emission) in self.fixtures.items()
        }

    def restore(self):
        """Restore composed light inputs without writing any source asset."""
        for emitters, emission in self.fixtures.values():
            for _, attrs, base in emitters:
                for key, attr in attrs.items():
                    attr.Set(Gf.Vec3f(*base[key]) if key == 'color' else base[key])
            for inp, _, base in emission:
                inp.Set(base)
