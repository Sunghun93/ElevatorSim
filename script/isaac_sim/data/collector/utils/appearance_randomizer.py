"""Collector-owned episode appearance, independent of motion and success counters."""
from copy import deepcopy
import hashlib
import json
import random

from symbol_catalog import SymbolCatalog
from button_led import neutral_mask, sample_led


def channel_seed(seed, episode_id, channel):
    message = json.dumps([int(seed), int(episode_id), str(channel)], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], 'big')


def configure_appearance(cfg, policy, mode, floors):
    """Resolve indicator coverage and ownership BEFORE constructing controllers."""
    if not policy.active(mode):
        return None
    cfg.appearance_policy = policy
    catalog = SymbolCatalog(cfg.symbol_dir)
    indicator = policy.channel('indicator')
    if indicator['mode'] != 'original':
        cfg.floor_styles, cfg.arrow_variants = catalog.indicator(floors, indicator)
    return catalog


class AppearanceRandomizer:
    def __init__(self, ev, policy, seed, catalog):
        from button_appearance import ButtonAppearance, face_geometry
        from light_controller import LightController
        self.ev, self.policy, self.seed, self.catalog = ev, policy, seed, catalog
        self.next_id, self.snapshot = 0, None
        from appearance_replay import AppearanceReplay
        self.replay = AppearanceReplay(policy.replay) if policy.replay else None
        self.groups, self.adapters = {}, {}
        buttons = ev.buttons
        unknown_original = set(policy.channel('cabin_buttons').get('original_keys', [])) - set(buttons._cabin_buttons)
        if unknown_original:
            raise ValueError(f'cabin_buttons.original_keys absent from stage: {sorted(unknown_original)}')
        targets = []
        for (floor, direction), prim in sorted(buttons._hall_buttons.items()):
            targets.append(('hall_buttons', 'hall', direction, f'hall_{direction}:{floor}', prim))
        for key, prim in sorted(buttons._cabin_buttons.items()):
            if key in policy.channel('cabin_buttons').get('original_keys', []):
                catalog.excluded.append(f'cabin:{key}: explicitly original (no semantic substitution)')
                continue
            kind = 'cabin' if (catalog.root/f'inside_btn/{key}/basic/floor_{key}.png').exists() else 'special'
            targets.append(('cabin_buttons', kind, key, f'cabin:{key}', prim))
        for channel, kind, key, button_key, prim in targets:
            if policy.channel(channel)['mode'] == 'original':
                continue
            target = buttons.symbol_target_path(prim)
            shape, aspect = face_geometry(ev.stage, target)
            group_id = f'{channel}/{kind}/{shape}/{aspect:g}'
            group = self.groups.setdefault(group_id, dict(channel=channel, kind=kind, shape=shape, aspect=aspect, targets=[]))
            group['targets'].append(dict(key=key, button_key=button_key, prim=target))
        for channel in ('hall_buttons','cabin_buttons'):
            if policy.channel(channel)['mode'] != 'original' and not any(g['channel'] == channel for g in self.groups.values()):
                raise ValueError(f'{channel}: no targets')
        if policy.channel('indicator')['mode'] != 'original' and not ev.indicators.list_indicators():
            raise ValueError('indicator: no targets')
        # Validate ALL groups before binding any adapter.
        for group_id, group in sorted(self.groups.items()):
            p = policy.channel(group['channel'])
            families = p['families'] if group['kind'] == 'hall' else p['floor_families' if group['kind'] == 'cabin' else 'special_families']
            keys = sorted({t['key'] for t in group['targets']})
            group['pool'] = catalog.buttons(group['kind'], keys, group['shape'], group['aspect'], families, p.get('basic_styles','auto'))
            if 'background_rgb' in p:
                for entries in group['pool'].values():
                    for selection in entries.values():
                        selection['background_rgb'] = list(p['background_rgb'])
            filtered_for_led = False
            if policy.channel('button_led')['mode'] != 'original':
                for family, entries in list(group['pool'].items()):
                    try:
                        masks = {k: catalog.image(neutral_mask(catalog.root, v)) for k, v in entries.items()}
                    except ValueError as exc:
                        catalog.excluded.append(f'{group_id}:{family}: LED randomization unsupported: {exc}')
                        # A non-emissive reference design cannot implement LED
                        # on/off, for cabin buttons just as for hall buttons.
                        del group['pool'][family]
                        filtered_for_led = True
                        continue
                    for k, v in entries.items():
                        v['neutral_emission'] = masks[k]
            minimum = 2 if p['mode'] == 'random' else 1
            if filtered_for_led and len(group['pool']) == 1:
                # Open/close can have only one working emissive design left.
                # Keep its LED functional and report the reduced design pool.
                minimum = 1
                print(f'[appearance] {group_id}: one LED-capable design remains; using {next(iter(group["pool"]))}')
            if len(group['pool']) < minimum:
                raise ValueError(f'{group_id}: needs {minimum} compatible candidates, got {list(group["pool"])}; exclusions={catalog.excluded}')
            if p['mode'] == 'fixed' and len(group['pool']) != 1:
                raise ValueError(f'{group_id}: fixed must resolve to exactly one candidate')
        for group in self.groups.values():
            if group['kind'] == 'cabin':
                from button_led import readable_unlit_face
                for selections in group['pool'].values():
                    for selection in selections.values():
                        selection['base'] = catalog.image(readable_unlit_face(catalog.root, selection))
            for target in group['targets']:
                key = target['button_key']
                adapter = ButtonAppearance(ev.stage, target['prim'], f'{ev.cfg.env_prefix}/Looks/_Appearance_{key.replace(":","_")}', catalog.root)
                self.adapters[key] = adapter
                buttons._led_materials[key] = adapter.material
                buttons._led_on_state[key] = False
                buttons._appearance_adapters[key] = adapter
                # Deterministic bootstrap appearance, without consuming an episode ID.
                adapter.apply(group['pool'][sorted(group['pool'])[0]][target['key']])
        self.lights = LightController(ev.stage, policy.channel('lights'), f'{ev.cfg.env_prefix}/Looks/AppearanceLights')
        self.catalog_meta = catalog.snapshot()
        self._frames, self._counts, self._elapsed = {}, {}, 0.
        print('[appearance preflight] '+json.dumps(dict(groups={k:sorted(g['pool']) for k,g in self.groups.items()}, excluded=catalog.excluded), sort_keys=True))

    def prepare_next(self):
        ind = self.ev.indicators
        if self.replay is not None:
            result = self.replay.next()
            self._validate_replay(result)
        else:
            episode_id = self.next_id
            self.next_id += 1
            seeds = {name:channel_seed(self.seed, episode_id, name) for name in ('indicator','hall_buttons','cabin_buttons','lights')}
            result = dict(schema_version=2, appearance_id=episode_id, run_seed=self.seed, channel_seeds=seeds,
                          policy=deepcopy(self.policy.channels), catalog_fingerprint=self.catalog_meta['fingerprint'],
                          profile_hashes=self.catalog_meta['profiles'],
                          excluded=self.catalog_meta['excluded'], buttons={})
            ind = self.ev.indicators
            if self.policy.channel('indicator')['mode'] != 'original':
                rng = random.Random(seeds['indicator'])
                style, variant = rng.choice(ind._floor_styles), rng.choice(ind._arrow_variants)
                files = [self.catalog.image(f'indicator/floor/{f}/floor_{f}_{style}.png') for f in ind._floor_order]
                files += [self.catalog.image(f'indicator/arrow/{d}/whole/whole_{d}_{variant}.png') for d in ('up','down')]
                result['indicator'] = dict(style=style, arrow_variant=variant, files=files,
                                           targets=[s.wrapper_path for s in ind._sets()])
            for group_id, group in sorted(self.groups.items()):
                rng = random.Random(channel_seed(self.seed,episode_id,group_id))
                family = rng.choice(sorted(group['pool']))
                result['buttons'][group_id] = dict(family=family, selection=group['pool'][family], targets=group['targets'],
                                                   seed=channel_seed(self.seed,episode_id,group_id))
            result['button_led'] = {}
            led_policy = self.policy.channel('button_led')
            if led_policy['mode'] != 'original':
                for group in result['buttons'].values():
                    for target in group['targets']:
                        key = target['button_key']
                        if 'neutral_emission' in group['selection'][target['key']]:
                            result['button_led'][key] = sample_led(self.seed, episode_id, key, led_policy)
                        else:
                            result['button_led'][key] = dict(excluded='design has no emission mask')
            result['lights'] = self.lights.sample(random.Random(seeds['lights']))
        # Capture only input values, never roll back scene structure during physics.
        attrs = []
        for adapter in self.adapters.values():
            from pxr import UsdShade
            uv = UsdShade.Shader.Get(self.ev.stage, str(adapter.material.GetPath())+'/UVXform')
            for inp in (uv.GetInput('scale'), uv.GetInput('translation'),
                        adapter.base.GetInput('wrapS'), adapter.base.GetInput('wrapT'),
                        adapter.emission.GetInput('wrapS'), adapter.emission.GetInput('wrapT')):
                attrs.append((inp.GetAttr(), inp.Get()))
            for inp in (adapter.base.GetInput('file'), adapter.emission.GetInput('file'),
                        adapter.emission.GetInput('scale'), adapter.base.GetInput('scale'),
                        adapter.base.GetInput('bias'), adapter.metallic, adapter.roughness):
                attrs.append((inp.GetAttr(),inp.Get()))
        if 'indicator' in result:
            for display in ind._sets():
                for kind in ('combined','number','direction'):
                    inp = getattr(display,kind+'_tex')
                    if inp:
                        attrs.append((inp.GetAttr(),inp.Get()))
        for emitters, emission in self.lights.fixtures.values():
            for _, inputs, _ in emitters:
                attrs.extend((a,a.Get()) for a in inputs.values())
            attrs.extend((inp.GetAttr(),inp.Get()) for inp,_,_ in emission)
        prior_indicator = (ind._active_style, ind._active_arrow, ind.display_state)
        prior_adapters = {k:deepcopy(a.selection) for k,a in self.adapters.items()}
        try:
            self._apply(result)
            if self.replay is not None:
                self._verify_replay(result)
        except Exception:
            for attr, value in attrs:
                attr.Clear() if value is None else attr.Set(value)
            ind._active_style, ind._active_arrow, state = prior_indicator
            ind._current_floor, ind._current_direction = state
            for key, value in prior_adapters.items():
                self.adapters[key].selection = value
            print(f'[appearance failed] id={episode_id}; recording forbidden')
            raise
        self.snapshot = deepcopy(result)
        self._frames, self._counts, self._elapsed = {}, {}, 0.
        print('[appearance] '+json.dumps(self.snapshot, sort_keys=True, allow_nan=False))
        return self.snapshot

    def _validate_replay(self, result):
        if result.get('schema_version') != 2 or result['policy'] != self.policy.channels:
            raise ValueError('replay schema/policy mismatch')
        if (result['catalog_fingerprint'] != self.catalog_meta['fingerprint']
                or result['profile_hashes'] != self.catalog_meta['profiles']):
            raise ValueError('replay catalog mismatch')
        if set(result['buttons']) != set(self.groups):
            raise ValueError('replay button groups mismatch')
        for key, group in result['buttons'].items():
            if group['targets'] != self.groups[key]['targets']:
                raise ValueError('replay target mismatch: ' + key)
        if result.get('indicator', {}).get('targets') != [s.wrapper_path for s in self.ev.indicators._sets()]:
            raise ValueError('replay indicator target mismatch')
        def check(value):
            if isinstance(value, dict):
                if {'path', 'sha256', 'size', 'mode'} <= set(value):
                    self.catalog.image(value['path'], expected=value)
                for child in value.values(): check(child)
            elif isinstance(value, list):
                for child in value: check(child)
        check(result)

    def _verify_replay(self, result):
        from appearance_replay import appearance_hash
        # LightController.apply replaces `applied` with actual USD attribute reads.
        if appearance_hash(result) != self.replay.current['appearance_sha256']:
            raise ValueError('replay actual light inputs differ from Fixed')
        ind = result['indicator']
        if (self.ev.indicators._active_style, self.ev.indicators._active_arrow) != (ind['style'], ind['arrow_variant']):
            raise ValueError('replay indicator activation mismatch')
        for group in result['buttons'].values():
            for target in group['targets']:
                a = self.adapters[target['button_key']]
                for sampler, channel in ((a.base, 'base'), (a.emission, 'emission')):
                    if sampler.GetInput('file').Get().path != str(a.root/a.selection[channel]['path']):
                        raise ValueError('replay texture input mismatch')
                if abs(float(a.metallic.Get())-a.selection['metallic']) > 1e-6 or abs(float(a.roughness.Get())-a.selection['roughness']) > 1e-6:
                    raise ValueError('replay material input mismatch')
                led = result['button_led'].get(target['button_key'], {})
                if 'linear_rgb' in led and a.selection['led'] != led['linear_rgb']:
                    raise ValueError('replay LED mismatch')

    def mark_saved(self):
        if self.replay is not None:
            self.replay.saved()

    def _apply(self, result):
        if 'indicator' in result:
            value = result['indicator']
            self.ev.indicators.apply_style(value['style'], value['arrow_variant'])
        for group in result['buttons'].values():
            for target in group['targets']:
                selection = deepcopy(group['selection'][target['key']])
                led = result.get('button_led', {}).get(target['button_key'])
                if led is not None and 'linear_rgb' in led:
                    selection['original_led'] = selection['led']
                    selection['led'] = led['linear_rgb']
                    selection['emission'] = selection['neutral_emission']
                    selection['independent_led'] = True
                self.adapters[target['button_key']].apply(selection)
        self.lights.apply(result['lights'])

    def observe(self, cameras, dt):
        if self.snapshot is None or self.ready(cameras):
            return
        self._elapsed += dt
        for name, camera in cameras.items():
            # Reading data forces the sensor's lazy buffer update. frame is a public
            # Isaac Lab Camera counter, not the number of calls to update().
            rgb = camera.data.output.get('rgb')
            frame = tuple(int(v) for v in camera.frame.tolist())
            if rgb is not None and rgb.numel() and frame != self._frames.get(name):
                if name in self._frames:
                    self._counts[name] = self._counts.get(name,0)+1
                self._frames[name] = frame
        if self._elapsed > self.policy.timeout_seconds and not self.ready(cameras):
            raise RuntimeError(f'appearance camera warmup timed out: {self._counts}')

    def ready(self, cameras):
        return self.snapshot is not None and bool(cameras) and all(self._counts.get(n,0) >= self.policy.warmup_frames for n in cameras)

    def recording_snapshot(self, cameras):
        if not self.ready(cameras):
            raise RuntimeError('appearance is not ready for recording')
        result = deepcopy(self.snapshot)
        if self.replay is not None:
            result['pairing'] = self.replay.metadata()
            result['replay_verification'] = 'applied_lights_materials_indicator_checked'
        result['capture_gate'] = dict(method='fresh_camera_frames_after_texture_apply', frames=dict(self._counts),
                                      texture_residency_verified=False)
        return result
