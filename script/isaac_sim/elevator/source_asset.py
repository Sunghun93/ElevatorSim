"""Read source-appearance metadata directly from the selected cabin USD.

This never selects an alternative asset or requires an external manifest.
"""


def is_source_assembly(library):
    from pxr import Sdf
    layer = Sdf.Layer.FindOrOpen(str(library.cabin_usd))
    return bool(layer and layer.customLayerData.get('sourceAssemblyInstalled', False))


def configure_source_appearance(library, cfg):
    if is_source_assembly(library):
        cfg.preserve_source_appearance = True
        cfg.randomize_led_appearance = False
