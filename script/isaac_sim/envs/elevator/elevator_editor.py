"""Live editor for build_elevator.py --gui. All viewport edits stay in a scratch stage."""

from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

from build_elevator import (
    BUILDERS, author_staged_build, is_skip, parse_button_sel, parse_call_panel_sel,
    prepare_build, publish_staged_build,
)
from geometry_resolver import DOOR_CABIN_COMPATIBILITY


def build_preview(source, directory):
    # Component filenames come from editable YAML. Even an incomplete edit must
    # never turn a preview write into a write outside its temporary directory.
    def check_paths(mapping):
        for key, value in mapping.items():
            if isinstance(value, dict):
                check_paths(value)
            elif key in ('filename', 'output_file') and value is not None:
                path = Path(value)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError(f"{key} must be a relative component path: {value}")

    spec, resolved = prepare_build(source)
    name = spec['name']
    if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
        raise ValueError("name must be a filename without directory components")
    target = Path(spec['output_root']).resolve()
    check_paths(spec)
    directory.mkdir()
    top = author_staged_build(spec, resolved, directory)
    return top, target, resolved


def yaml_text(value):
    return yaml.safe_dump(value, sort_keys=False, allow_unicode=True).removesuffix('...\n').rstrip()


class ElevatorEditor:
    def __init__(self, source, stage, scratch, worker):
        from omni import ui
        from pxr import Sdf, UsdGeom

        self.source = copy.deepcopy(source)
        self.scratch = scratch
        self.worker = worker
        self.stage = stage
        self.colors = Sdf.Layer.CreateAnonymous("component-colors.usda")
        stage.GetSessionLayer().subLayerPaths.append(self.colors.identifier)
        self.reference = UsdGeom.Xform.Define(stage, '/World').GetPrim().GetReferences()
        self.revision = 0
        self.pending_at = time.monotonic()
        self.job = None
        self.displayed = None
        self.errors = {}
        self.window = ui.Window("Elevator Builder", width=385, height=710)
        with self.window.frame:
            with ui.VStack(spacing=6):
                with ui.HStack(height=28, spacing=4):
                    self.hall_button = ui.Button("Hall view", enabled=False,
                                                 clicked_fn=partial(self.camera, 'hall'))
                    self.cabin_button = ui.Button("Cabin view", enabled=False,
                                                  clicked_fn=partial(self.camera, 'cabin'))
                    self.panel_button = ui.Button("Control panel", enabled=False,
                                                  clicked_fn=partial(self.camera, 'panel'))
                with ui.HStack(height=20, spacing=4):
                    self.highlight = ui.SimpleBoolModel(True)
                    ui.CheckBox(self.highlight, width=20)
                    ui.Label("Highlight unpainted parts", tooltip="Viewport colors for inspecting the assembly")
                    self.highlight.add_value_changed_fn(self.highlight_parts)
                with ui.ScrollingFrame():
                    with ui.VStack(height=0, spacing=4):
                        self.controls()
                self.status = ui.Label("Preparing preview...", height=0, word_wrap=True)
                self.create_button = ui.Button("Create", height=36, enabled=False,
                                               clicked_fn=self.create)
        self.window.deferred_dock_in("Stage", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)

    def controls(self):
        from omni import ui

        spec = self.source
        with ui.CollapsableFrame("Output"):
            with ui.VStack(height=0):
                self.field(spec, 'name', literal=True)
                self.field(spec, 'output_root', literal=True)
        for part, values in (spec.get('geometry') or {}).items():
            with ui.CollapsableFrame(f"Geometry / {part} (m)", collapsed=part != 'doorway'):
                with ui.VStack(height=0):
                    for key in values:
                        self.field(values, key)
        with ui.CollapsableFrame("Building", collapsed=True):
            with ui.VStack(height=0):
                if 'building' in spec:
                    for key in spec['building']:
                        self.field(spec['building'], key)
                elif 'floor' in spec:
                    self.field(spec, 'floor')

        selection = spec.get('selection') or {}
        spec['selection'] = selection
        with ui.CollapsableFrame("Components"):
            with ui.VStack(height=0, spacing=2):
                self.structure_fields(selection)
                # Legacy specs may keep the shape on panel.call_panel itself.
                panel = selection.setdefault('panel', {})
                legacy_panel = spec.get('panel', {}).get('call_panel', {})
                if 'shape' in legacy_panel:
                    panel['call_panel'] = parse_call_panel_sel(spec)
                    del legacy_panel['shape']
                self.choice(panel, 'call_panel', ['rectangle', 'circle'], default='rectangle')
                with ui.CollapsableFrame("Buttons", collapsed=True):
                    with ui.VStack(height=0):
                        self.button_fields(selection)
                with ui.CollapsableFrame("Cabin equipment", collapsed=True):
                    with ui.VStack(height=0):
                        self.equipment_fields(selection)
                for key in ('indicator', 'hall_lantern', 'hall_lantern_color'):
                    with ui.CollapsableFrame(f"{key} (YAML)", collapsed=True):
                        self.field(selection, key, block=True)

        with ui.CollapsableFrame("Component parameters (YAML)", collapsed=True):
            with ui.VStack(height=0):
                for group in ('wall', 'door', 'cabin', 'button', 'indicator', 'hall_lantern',
                              'cabin_component', 'panel', 'exterior'):
                    if group in spec:
                        with ui.CollapsableFrame(group, collapsed=True):
                            with ui.VStack(height=0):
                                for key in spec[group]:
                                    with ui.CollapsableFrame(str(key), collapsed=True):
                                        self.field(spec[group], key, block=True)

    def structure_fields(self, selection):
        choices = {key: [None] + [v for group, v in BUILDERS if group == key
                                  and v in self.source.get(key, {})]
                   for key in ('wall', 'door', 'cabin')}
        models = {}

        def pair(peer, matches, value):
            match = matches.get(value)
            if (match and match in choices[peer] and not is_skip(selection.get(peer))
                    and selection[peer] != match):
                models[peer].set_value(choices[peer].index(match))

        self.choice(selection, 'wall', choices['wall'])
        models['door'] = self.choice(selection, 'door', choices['door'],
                                     on_pick=partial(pair, 'cabin', DOOR_CABIN_COMPATIBILITY))
        matching_door = {cabin: door for door, cabin in DOOR_CABIN_COMPATIBILITY.items()}
        models['cabin'] = self.choice(selection, 'cabin', choices['cabin'],
                                      on_pick=partial(pair, 'door', matching_door))

    def button_fields(self, selection):
        try:
            buttons = parse_button_sel(self.source)
        except ValueError:
            self.field(selection, 'button', block=True)
            return
        # Normalize the draft so either legacy shorthand or a per-key layout
        # can be edited with the same dropdowns. Retain all override keys.
        cabin = {'default': buttons['cabin_default'], 'overrides': buttons['cabin_overrides']}
        selection['button'] = {'hall': buttons['hall'], 'cabin': cabin}
        options = [None] + [v for group, v in BUILDERS if group == 'button'
                            and v in self.source.get('button', {})]
        self.choice(selection['button'], 'hall', options)
        self.choice(cabin, 'default', options, label='cabin')
        self.field(cabin, 'overrides')

    def equipment_fields(self, selection):
        from omni import ui

        selected = selection.get('cabin_components', [])
        if not isinstance(selected, list):
            self.field(selection, 'cabin_components', block=True)
            return

        def toggle(entry, model):
            if model.as_bool:
                selected.append(entry)
            else:
                selected[:] = [item for item in selected if item != entry]
            selection['cabin_components'] = selected
            self.changed()

        for kind, catalog in self.source.get('cabin_component', {}).items():
            for variant in catalog.get('variants', {}):
                entry = {'type': kind, 'variant': variant}
                with ui.HStack(height=22):
                    model = ui.SimpleBoolModel(entry in selected)
                    ui.CheckBox(model, width=22)
                    ui.Label(f"{kind} / {variant}")
                    model.add_value_changed_fn(partial(toggle, entry))

    def choice(self, mapping, key, options, default=None, label=None, on_pick=None):
        from omni import ui

        value = mapping.get(key, default)
        if None in options and is_skip(value):
            value = None
        if value not in options:
            options.insert(0, value)
        with ui.HStack(height=24):
            ui.Label(label or key, width=125)
            combo = ui.ComboBox(options.index(value), *[str(x) if x is not None else 'Skip'
                                                        for x in options])

        def select(model, item):
            mapping[key] = options[model.get_item_value_model().as_int]
            if on_pick:
                on_pick(mapping[key])
            self.changed()

        combo.model.add_item_changed_fn(select)
        return combo.model.get_item_value_model()

    def field(self, mapping, key, *, literal=False, block=False, default=None):
        from omni import ui

        value = mapping.get(key, default)
        # Keep floor identifiers such as "01" intact. Collections retain their
        # YAML types and can be extended directly in the same field.
        literal = literal or (isinstance(value, str) and not block)
        if literal:
            initial = str(value) if value is not None else ''
        elif isinstance(value, (list, dict)) and not block:
            initial = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True,
                                     width=sys.maxsize).strip()
        else:
            initial = yaml_text(value)
        model = ui.SimpleStringModel(initial)
        if block:
            ui.StringField(model, multiline=True, height=min(220, max(62, 19 * len(initial.splitlines()))))
        else:
            with ui.HStack(height=24):
                ui.Label(str(key), width=125)
                ui.StringField(model)

        def edit(current):
            text = current.as_string
            field_id = (id(mapping), key)
            try:
                mapping[key] = text if literal else yaml.safe_load(text)
                self.errors.pop(field_id, None)
            except yaml.YAMLError as exc:
                self.errors[field_id] = f"{key}: {exc}"
            self.changed()

        model.add_value_changed_fn(edit)

    def changed(self):
        self.revision += 1
        self.create_button.enabled = False
        if self.errors:
            self.pending_at = None
            self.show_error(next(iter(self.errors.values())))
        else:
            self.pending_at = time.monotonic() + 0.35
            self.status.text = "Updating preview..."

    def show_error(self, message):
        prefix = "Showing previous preview. " if self.displayed else ""
        self.status.text = f"{prefix}{message}"

    def highlight_parts(self, model):
        """Give bare door leaves and controls contrast in the viewport-only layer."""
        from pxr import Usd, UsdGeom, UsdShade

        self.colors.Clear()
        if not model.as_bool:
            return
        with Usd.EditContext(self.stage, self.colors):
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath('/World')):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                color_attr = UsdGeom.Gprim(prim).GetDisplayColorAttr()
                if color_attr.HasAuthoredValueOpinion():
                    continue
                path = prim.GetPath().pathString
                if '/landing_door/' in path or '/cabin/door/' in path:
                    color = (0.25, 0.33, 0.40) if 'left_door' in path else (0.30, 0.39, 0.46)
                elif '_btn/' in path:
                    color = (0.69, 0.56, 0.31)
                elif '/panel/' in path or '_indicator' in path:
                    color = (0.11, 0.16, 0.21)
                else:
                    continue
                if not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
                    color_attr.Set([color])

    def update(self):
        """Only the UI thread touches the viewport. Coalesce edits while USD is authored."""
        from pxr import Sdf

        if self.job is not None:
            revision, directory, future = self.job
            if not future.done():
                return
            self.job = None
            try:
                top, target, resolved = future.result()
                if revision == self.revision:
                    if not self.reference.SetReferences([Sdf.Reference(str(top))]):
                        raise ValueError(f"Could not display {top.name}")
                    previous = self.displayed
                    self.displayed = (top, target, resolved)
                    self.highlight_parts(self.highlight)
                    self.hall_button.enabled = bool(resolved['wall'])
                    self.cabin_button.enabled = bool(resolved['cabin'])
                    self.panel_button.enabled = bool(resolved['cabin'])
                    if previous is None:
                        import omni.kit.commands
                        omni.kit.commands.execute("SetLightingMenuMode", lighting_mode="camera")
                    if previous is None or previous[2]['selection'] != resolved['selection']:
                        self.camera('hall' if resolved['wall'] else 'cabin')
                    if previous:
                        shutil.rmtree(previous[0].parent, ignore_errors=True)
                    self.status.text = f"Ready to create\n{target / top.name}"
                    self.create_button.enabled = True
            except Exception as exc:
                if revision == self.revision:
                    self.show_error(str(exc))
            finally:
                if not self.displayed or directory != self.displayed[0].parent:
                    shutil.rmtree(directory, ignore_errors=True)
        if self.pending_at is not None and time.monotonic() >= self.pending_at:
            directory = self.scratch / str(self.revision)
            self.pending_at = None
            future = self.worker.submit(build_preview, copy.deepcopy(self.source), directory)
            self.job = self.revision, directory, future

    def camera(self, side):
        from isaacsim.core.utils.viewports import set_camera_view

        resolved = self.displayed[2]
        if side == 'hall':
            wall = resolved['wall']
            span = max(wall['width'], wall['height'])
            target = (0, 0, wall['height'] * 0.46)
            eye = (span * 0.24, span * 1.4, target[2] + span * 0.16)
        else:
            cabin = resolved['cabin']
            front = resolved['assembly']['cabin_root_y'] - cabin['door_offset']
            if side == 'panel':
                eye = (-0.2 * cabin['width'], front - 0.89 * cabin['depth'], 0.56 * cabin['height'])
                target = (0.15 * cabin['width'], front, 0.48 * cabin['height'])
            else:
                eye = (0.25 * cabin['width'], front - 0.10 * cabin['depth'], 0.56 * cabin['height'])
                target = (0, front - cabin['depth'], 0.47 * cabin['height'])
        set_camera_view(eye=eye, target=target)

    def create(self):
        if not self.create_button.enabled:
            return
        top, target, _ = self.displayed
        try:
            publish_staged_build(top.parent, target)
        except Exception as exc:
            self.status.text = f"Create failed: {exc}"
            return
        self.create_button.enabled = False
        self.status.text = f"Created\n{target / top.name}"


def run_editor(source):
    if not isinstance(source, dict):
        print("[error] spec must be a YAML mapping", file=sys.stderr)
        return 1
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})
    try:
        import omni.usd
        from pxr import UsdGeom

        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        with tempfile.TemporaryDirectory(prefix='elevator-preview-') as scratch:
            with ThreadPoolExecutor(max_workers=1) as worker:
                editor = ElevatorEditor(source, stage, Path(scratch), worker)
                while app.is_running() and editor.window.visible:
                    app.update()
                    editor.update()
            context.close_stage()
        return 0
    finally:
        app.close()
