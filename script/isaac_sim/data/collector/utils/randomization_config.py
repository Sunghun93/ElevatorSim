"""Strict, host-only parser for the top-level collector appearance policy."""
from copy import deepcopy
from dataclasses import dataclass, field
import math
import re

CHANNELS = ('indicator', 'hall_buttons', 'cabin_buttons', 'lights', 'button_led')
_ID = re.compile(r'^[A-Za-z0-9_-]+$')


@dataclass
class RandomizationSpec:
    enabled: bool = False
    modes: tuple = ('auto', 'teleop')
    channels: dict = field(default_factory=dict)
    warmup_frames: int = 8
    timeout_seconds: float = 30.0
    replay: dict = field(default_factory=dict)

    def active(self, mode):
        return self.enabled and mode in self.modes

    def channel(self, name):
        return self.channels.get(name, {'mode': 'original'})


def _mapping(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f'{label}: expected mapping with keys {sorted(allowed)}')
    return deepcopy(value)


def _ids(value, label, *, auto=False, integers=False):
    if auto and value == 'auto':
        return value
    if not isinstance(value, list) or not value:
        raise ValueError(f'{label}: nonempty list required')
    for item in value:
        valid = type(item) is int and item > 0 if integers else isinstance(item, str) and _ID.fullmatch(item)
        if not valid:
            raise ValueError(f'{label}: invalid ID {item!r}')
    if len(set(value)) != len(value):
        raise ValueError(f'{label}: duplicate values')
    return value


def _range(value, label, *, low=0, high=float('inf')):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
            or not low < value[0] <= value[1] <= high):
        raise ValueError(f'{label}: finite ordered range in ({low}, {high}] required')
    return value


def _closed_range(value, label, high=1):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
            or not 0 <= value[0] <= value[1] <= high):
        raise ValueError(f'{label}: ordered range in [0, {high}] required')
    return value


def _light_policy(policy, label, grouped=False):
    mode = policy.setdefault('mode', 'random' if grouped else 'original')
    if mode not in ('original', 'fixed', 'random'):
        raise ValueError(f'{label}.mode: original | fixed | random required')
    if mode == 'original':
        if set(policy) != {'mode'}:
            raise ValueError(f'{label}: original accepts only mode')
        return policy
    if 'groups' in policy:
        if grouped or set(policy) != {'mode', 'groups'} or mode != 'random':
            raise ValueError(f'{label}: groups requires mode=random and no global sampling options')
        groups = policy['groups']
        if not isinstance(groups, dict) or not groups:
            raise ValueError(f'{label}.groups: nonempty mapping required')
        for name, value in groups.items():
            if not isinstance(name, str) or not _ID.fullmatch(name):
                raise ValueError(f'{label}.groups: invalid group name')
            child = _mapping(value, ('mode', 'targets', 'brightness', 'kelvin', 'rgb',
                                     'rgb_range', 'hsv', 'sampling'), f'{label}.{name}')
            groups[name] = _light_policy(child, f'{label}.{name}', grouped=True)
        return policy
    if grouped:
        policy.setdefault('sampling', 'location')
    targets = policy.get('targets')
    if (not isinstance(targets, list) or not targets
            or any(not isinstance(p, str) or not p.startswith('/') or '..' in p for p in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError(f'{label}.targets: unique absolute stage paths/patterns required')
    if policy.get('sampling', 'location') not in ('location', 'fixture'):
        raise ValueError(f'{label}.sampling: location | fixture required')
    brightness = _range(policy.setdefault('brightness', [1.0, 1.0]), f'{label}.brightness')
    colors = set(policy) & {'kelvin', 'rgb', 'rgb_range', 'hsv'}
    if len(colors) > 1:
        raise ValueError(f'{label}: kelvin/rgb/rgb_range/hsv are mutually exclusive')
    variable = brightness[0] != brightness[1]
    if 'kelvin' in policy:
        v = _range(policy['kelvin'], f'{label}.kelvin', low=999, high=10000)
        variable |= v[0] != v[1]
    if 'rgb' in policy:
        v = policy['rgb']
        if (not isinstance(v, list) or not v
                or any(not isinstance(c, list) or len(c) != 3 or any(
                    type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in c) for c in v)):
            raise ValueError(f'{label}.rgb: linear RGB triples in [0,1] required')
        if len({tuple(c) for c in v}) != len(v):
            raise ValueError(f'{label}.rgb: duplicate colors')
        variable |= len(v) > 1
    for option, keys in [('rgb_range', ('r', 'g', 'b')), ('hsv', ('h', 's', 'v'))]:
        if option not in policy:
            continue
        values = _mapping(policy[option], keys, f'{label}.{option}')
        if set(values) != set(keys):
            raise ValueError(f'{label}.{option}: all {keys} required')
        for key in keys:
            v = _closed_range(values[key], f'{label}.{option}.{key}', 360 if key == 'h' else 1)
            variable |= v[0] != v[1]
    if (mode == 'random') != variable:
        raise ValueError(f'{label}: random requires varying values; fixed requires singleton values')
    return policy


def parse_randomization(data):
    for block in ('common', 'auto', 'teleop', 'inference', 'schedule'):
        if isinstance(data.get(block), dict) and 'randomization' in data[block]:
            raise ValueError('randomization must be top-level, alongside mode')
    if 'randomization' not in data:
        return RandomizationSpec()
    raw = _mapping(data['randomization'], (*CHANNELS, 'enabled', 'modes', 'warmup_frames', 'timeout_seconds', 'replay'), 'randomization')
    enabled = raw.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('randomization.enabled must be bool')
    modes = _ids(raw.get('modes', ['auto', 'teleop']), 'randomization.modes')
    if set(modes) - {'auto', 'teleop', 'inference'}:
        raise ValueError('randomization.modes: unsupported mode')
    frames, timeout = raw.get('warmup_frames', 8), raw.get('timeout_seconds', 30.0)
    if type(frames) is not int or frames < 2:
        raise ValueError('randomization.warmup_frames must be integer >= 2')
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('randomization.timeout_seconds must be positive and finite')
    allowed = {
        'button_led': ('hsv',),
        'indicator': ('floor_styles', 'arrow_variants'),
        'hall_buttons': ('families', 'basic_styles', 'background_rgb'),
        'cabin_buttons': ('floor_families', 'special_families', 'original_keys'),
        'lights': ('targets', 'brightness', 'kelvin', 'rgb', 'rgb_range', 'hsv', 'groups', 'sampling'),
    }
    channels = {}
    for name in CHANNELS:
        policy = _mapping(raw.get(name, {'mode': 'original'}), ('mode', *allowed[name]), name)
        mode = policy.setdefault('mode', 'original')
        if mode not in ('original', 'fixed', 'random'):
            raise ValueError(f'{name}.mode: original | fixed | random required')
        if mode == 'original':
            if set(policy) != {'mode'}:
                raise ValueError(f'{name}: original does not accept unused randomization options')
        elif name == 'button_led':
            hsv = _mapping(policy.get('hsv'), ('h', 's', 'v'), 'button_led.hsv')
            if set(hsv) != {'h', 's', 'v'}:
                raise ValueError('button_led.hsv requires h, s, v')
            for key in hsv:
                _closed_range(hsv[key], 'button_led.hsv.' + key, 360 if key == 'h' else 1)
            if hsv['v'][0] <= 0:
                raise ValueError('button_led.hsv.v must be positive')
            variable = any(lo != hi for lo, hi in hsv.values())
            if (mode == 'random') != variable:
                raise ValueError('button_led: random needs varying ranges; fixed needs singleton ranges')
        elif name != 'lights':
            defaults = {'floor_styles': 'auto', 'arrow_variants': 'auto',
                        'families': ['basic', 'reference_profiles'], 'basic_styles': 'auto',
                        'floor_families': ['basic', 'serif', 'bold', 'gothic', 'reference_profiles'],
                        'special_families': ['basic', 'reference_profiles']}
            for key in allowed[name]:
                if key == 'background_rgb':
                    if key in policy:
                        color = policy[key]
                        if (not isinstance(color, list) or len(color) != 3
                                or any(type(v) not in (int, float) or not math.isfinite(v)
                                       or not 0 <= v <= 1 for v in color)):
                            raise ValueError(f'{name}.background_rgb: linear RGB triple in [0,1] required')
                    continue
                if key == 'original_keys':
                    if key in policy:
                        _ids(policy[key], f'{name}.{key}')
                    continue
                value = policy.setdefault(key, defaults[key])
                _ids(value, f'{name}.{key}', auto=key in ('floor_styles', 'arrow_variants', 'basic_styles'), integers=key == 'arrow_variants')
                if mode == 'fixed' and (value == 'auto' or len(value) != 1 or 'reference_profiles' in value):
                    raise ValueError(f'{name}.{key}: fixed requires one exact ID')
        else:
            policy = _light_policy(policy, 'lights')
        channels[name] = policy
    replay = _mapping(raw.get('replay', {}), ('manifest', 'output_dir', 'ledger', 'max_attempts'), 'randomization.replay')
    if replay:
        if not enabled or modes != ['auto']:
            raise ValueError('replay requires enabled=true and modes=[auto]')
        for key in ('manifest', 'output_dir', 'ledger'):
            if not isinstance(replay.get(key), str) or not replay[key].startswith('/'):
                raise ValueError('replay requires absolute ' + key)
        if type(replay.get('max_attempts', 10)) is not int or replay.get('max_attempts', 10) < 1:
            raise ValueError('replay max_attempts must be positive integer')
    return RandomizationSpec(replay=replay, enabled=enabled, modes=tuple(modes), channels=channels,
                             warmup_frames=frames, timeout_seconds=float(timeout))
