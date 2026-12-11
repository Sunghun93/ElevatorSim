"""Shared scene setup and Kit lifecycle for multifloor runs."""
import sys
import traceback

from scene_assembler import assemble_floors, assemble_landing_sills, preflight_scene_geometry
from source_asset import configure_source_appearance, is_source_assembly


def prepare_building(library, spec, cfg):
    """Apply building-specific appearance and validate its landing geometry."""
    configure_source_appearance(library, cfg)
    checked_facades = preflight_scene_geometry(library, spec)
    geometry = spec.geometry
    print(
        f"  [geometry] spec={spec.spec_path} doorway="
        f"{geometry.doorway_width:.3f}x{geometry.doorway_height:.3f}m "
        f"wall_t={geometry.wall_thickness:.3f}m "
        f"door_t={geometry.selected_door_thickness:.3f}m "
        f"cabin_y={geometry.cabin_root_y:.3f}m "
        f"facades_checked={len(checked_facades)}")


def add_default_lights(library):
    """Supply stage lighting only for buildings without source-authored lighting."""
    if is_source_assembly(library):
        return

    import isaaclab.sim as sim_utils

    dome = sim_utils.DomeLightCfg(intensity=800.0)
    dome.func("/World/dome", dome)
    distant = sim_utils.DistantLightCfg(intensity=2000.0)
    distant.func("/World/light", distant)


def assemble_floor_slots(stage, env_prefix, floors, plan, library, *, cfg, spec, random_gen):
    """Assemble the chosen facades and place their landing sills in the same slots."""
    mapping = assemble_floors(stage, env_prefix, floors, plan, library,
                              random_gen=random_gen, env_dock_y=cfg.env_dock_y)
    sills = assemble_landing_sills(stage, env_prefix, floors, asset_spec=spec)
    return mapping, sills


def run_and_close(main, simulation_app, *, clear_context=False):
    """Report the Python error before Kit shuts down and returns control to the shell."""
    try:
        main()
    except BaseException as error:
        if not (isinstance(error, SystemExit) and error.code in (None, 0)):
            import omni.kit.app

            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            omni.kit.app.get_app().post_uncancellable_quit(1)
        raise
    finally:
        if clear_context:
            from isaaclab.sim import SimulationContext

            SimulationContext.clear_instance()
        simulation_app.close()
