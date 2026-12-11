"""Read-only symbol catalog. IDs carry meaning; previews are never candidates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


class SymbolCatalog:
    def __init__(self, root, metadata_dir=None):
        self.root = Path(root).resolve()
        self.metadata_dir = Path(metadata_dir) if metadata_dir else self.root.parents[2] / 'docs/ev_symbol_manifests'
        self.files = {}
        self.excluded = []
        self.profiles = {}
        self.profile_hashes = {}
        for path in sorted(self.metadata_dir.glob('*.json')):
            data = json.loads(path.read_text())
            if 'entries' not in data:
                continue
            self.profiles[path.stem] = data
            self.profile_hashes[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()

    def image(self, relative, expected=None):
        from PIL import Image
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f'symbol escapes root: {relative}')
        key = str(path.relative_to(self.root))
        if key not in self.files:
            with Image.open(path) as img:
                img.load()
                if img.mode not in ('RGB', 'RGBA', 'L') or min(img.size) < 1:
                    raise ValueError(f'unsupported symbol image: {path}')
                self.files[key] = dict(path=key, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                       size=list(img.size), mode=img.mode)
        descriptor = self.files[key]
        if expected and any(descriptor[k] != expected[k] for k in ('sha256', 'size', 'mode')):
            raise ValueError(f'symbol metadata mismatch: {path}')
        return deepcopy(descriptor)

    def indicator(self, floors, policy):
        sets = [{p.stem[len(f'floor_{floor}_'):] for p in (self.root/'indicator/floor'/floor).glob(f'floor_{floor}_*.png')} for floor in floors]
        styles = set.intersection(*sets) if sets else set()
        for style in sorted(set.union(*sets) - styles if sets else set()):
            self.excluded.append(f'indicator:{style}: incomplete floor coverage')
        variants = []
        for p in sorted((self.root/'indicator/arrow/up/whole').glob('whole_up_*.png')):
            suffix = p.stem.removeprefix('whole_up_')
            if suffix.isdigit() and (self.root/f'indicator/arrow/down/whole/whole_down_{suffix}.png').is_file():
                variants.append(int(suffix))
        styles = self.select_pool(sorted(styles), policy['floor_styles'], 'indicator.floor_styles')
        variants = self.select_pool(sorted(variants), policy['arrow_variants'], 'indicator.arrow_variants')
        for style in styles:
            for floor in floors:
                self.image(f'indicator/floor/{floor}/floor_{floor}_{style}.png')
        for variant in variants:
            for direction in ('up', 'down'):
                self.image(f'indicator/arrow/{direction}/whole/whole_{direction}_{variant}.png')
        if policy['mode'] == 'random' and len(styles) * len(variants) < 2:
            raise ValueError('indicator random needs at least two distinct selections')
        return styles, variants

    @staticmethod
    def select_pool(available, requested, label):
        result = available if requested == 'auto' else requested
        if not result or set(result) - set(available):
            raise ValueError(f'{label}: requested={requested}, available={available}')
        return sorted(result)

    def buttons(self, kind, keys, shape, aspect, families, basic_styles='auto'):
        """Return only complete families compatible with every semantic key in a group."""
        expanded = set(families) - {'reference_profiles'}
        if 'reference_profiles' in families:
            expanded.update(self.profiles)
        unknown = expanded - set(self.profiles) - {'basic', 'serif', 'bold', 'gothic'}
        if unknown:
            raise ValueError(f'unknown button families: {sorted(unknown)}')
        result = {}
        for family in sorted(expanded):
            if family not in self.profiles:
                if kind == 'hall':
                    if family != 'basic':
                        raise ValueError(f'{family} is not a hall family')
                    up = {p.stem.removeprefix('up_') for p in (self.root/'outside_btn/up/basic').glob('up_*.png')}
                    down = {p.stem.removeprefix('down_') for p in (self.root/'outside_btn/down/basic').glob('down_*.png')}
                    styles = self.select_pool(sorted(up & down), basic_styles, 'hall_buttons.basic_styles')
                else:
                    styles = [None]
                for style in styles:
                    entries = {}
                    for key in keys:
                        rel = (f'outside_btn/{key}/{family}/{key}_{style}.png' if kind == 'hall'
                               else f'inside_btn/{key}/{family}/' + (f'floor_{key}.png' if kind == 'cabin' else f'door_{key}.png' if family == 'basic' and key in ('open','close') else f'{key}.png'))
                        if not (self.root/rel).is_file():
                            self.excluded.append(f'{kind}:{family}: missing key {key}')
                            break
                        file = self.image(rel)
                        entries[key] = dict(base=file, emission=file, legacy=True, led=[1., 1., 1.], metallic=0., roughness=.5)
                        if abs(aspect - 1.) > .05:
                            entries[key]['glyph_fit_aspect'] = aspect
                    else:
                        result[f'{family}:{style}' if style else family] = entries
                continue
            entries = {e['key']: e for e in self.profiles[family]['entries'] if e['kind'] == kind}
            missing = set(keys) - set(entries)
            if missing:
                self.excluded.append(f'{kind}:{family}: missing keys {sorted(missing)}')
                continue
            if any(e['design']['shape'] != shape or abs(float(e['design']['aspect']) / aspect - 1) > .05 for e in (entries[k] for k in keys)):
                self.excluded.append(f'{kind}:{family}: incompatible shape/aspect {shape}/{aspect:g}')
                continue
            selected = {}
            spaces = self.profiles[family]['color_space']
            if spaces.get('BaseColor') != 'sRGB' or spaces.get('EmissionMask') != 'raw/linear':
                raise ValueError(f'{family}: unsupported color spaces')
            for key in keys:
                entry = entries[key]
                files, design = entry['files'], entry['design']
                base = self.image(files['BaseColor']['path'], files['BaseColor'])
                mask = self.image(files['EmissionMask']['path'], files['EmissionMask'])
                color = design.get('led') or '#000000'
                srgb = [int(color[i:i+2], 16)/255 for i in (1, 3, 5)]
                linear = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in srgb]
                selected[key] = dict(base=base, emission=mask, legacy=False, led=linear,
                                     metallic=design['metallic'], roughness=design['roughness'])
            result[family] = selected
        explicitly_requested = set(families) - {'basic', 'serif', 'bold', 'gothic', 'reference_profiles'}
        if explicitly_requested - set(result):
            raise ValueError(f'explicit incompatible/incomplete profiles: {sorted(explicitly_requested-set(result))}')
        return result

    def snapshot(self):
        files = [self.files[k] for k in sorted(self.files)]
        content = dict(files=files, profiles=self.profile_hashes)
        return dict(fingerprint=hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest(),
                    files=files, profiles=deepcopy(self.profile_hashes), excluded=sorted(set(self.excluded)))
