"""Dependency-free layout and watertight circle panel triangulation (meters)."""

import bisect
import math


def _positive(value, label):
    if isinstance(value, bool):
        raise ValueError(f'call_panel: {label} must be a positive finite number')
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'call_panel: {label} must be a positive finite number') from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'call_panel: {label} must be a positive finite number')
    return result


def resolve_call_panel_layout(params):
    """Resolve both assembly and leaf coordinates; circle is explicitly opt-in."""
    shape = params.get('shape', 'rectangle')
    if shape not in ('rectangle', 'circle'):
        raise ValueError(f'call_panel.shape must be rectangle or circle, got {shape!r}')
    width, height, depth = (
        _positive(params[k], k) for k in ('width', 'height', 'depth'))
    hole = params['hole']
    margin = _positive(hole['margin_top'], 'hole.margin_top')
    spacing = _positive(hole['spacing'], 'hole.spacing')
    mount = params.get('button_mount')
    hole_w = _positive(mount['inner_w'] if mount else hole['width'], 'hole.width')
    hole_h = _positive(mount['inner_h'] if mount else hole['height'], 'hole.height')
    centers = (height / 2 - margin, height / 2 - margin - spacing)
    result = dict(shape=shape, width=width, height=height, depth=depth,
                  hole_w=hole_w, hole_h=hole_h, centers=centers)
    # Leave the legacy rectangle's detailed validation/authoring path intact.
    if shape == 'rectangle':
        return result
    if not math.isclose(width, height, rel_tol=0, abs_tol=1e-9):
        raise ValueError('call_panel circle requires width == height (diameter)')
    variant = params.get('button_variant')
    if variant not in (None, 'circle') or (mount and variant != 'circle'):
        raise ValueError('call_panel circle currently supports only circle hall buttons')
    if not math.isclose(hole_w, hole_h, rel_tol=0, abs_tol=1e-9):
        raise ValueError('call_panel circle requires circular cutouts (equal width/height)')
    outer_w, outer_h = hole_w, hole_h
    if mount:
        dims = {k: _positive(mount[k], k) for k in
                ('body_w', 'body_h', 'outer_w', 'outer_h')}
        outer_w, outer_h = dims['outer_w'], dims['outer_h']
        if not (dims['body_w'] < hole_w < outer_w
                and dims['body_h'] < hole_h < outer_h):
            raise ValueError('call_panel: expected body < cutout < bezel outer')
        # Cutout is a 64-sided inscribed polygon; verify the moving body fits.
        if max(dims['body_w'], dims['body_h']) >= hole_w * math.cos(math.pi / 64):
            raise ValueError('call_panel: circle cutout has insufficient body clearance')
    if spacing <= max(hole_h, outer_h):
        raise ValueError('call_panel: adjacent cutouts/bezels overlap or touch')
    for z in centers:
        # Existing circle buttons may have rectangular outer bezels. Enclose
        # the whole bezel rectangle, not just its axial radius.
        extent = (math.hypot(outer_w / 2, abs(z) + outer_h / 2) if mount
                  else abs(z) + hole_h / 2)
        if extent >= width / 2 * math.cos(math.pi / 128):
            raise ValueError('call_panel: button bezel/cutout exceeds circular panel edge')
    if depth <= 0.002:
        raise ValueError('call_panel: depth must exceed the 0.002 m back plate')
    return result


def circle_panel_surface(radius, hole_radius, centers, segments=128):
    """Return XZ vertices and CCW triangles of a disk minus two circular bores.

    Horizontal strips follow every polygon vertex Z. Splitting each strip at
    X=0 also at hole tips avoids T-junctions. No boolean/triangulation package
    or DCC application is required. Bore polygons use 64 segments, aligned
    with the existing 32-segment circle button.
    """
    if segments < 16 or segments % 4:
        raise ValueError('circle panel segments must be a multiple of 4 >= 16')

    def profile(r, center, n):
        return [(round(center + r * math.sin(-math.pi / 2 + math.pi * i / (n // 2)), 14),
                 round(r * math.cos(-math.pi / 2 + math.pi * i / (n // 2)), 14))
                for i in range(n // 2 + 1)]

    outside = profile(radius, 0, segments)
    holes = [profile(hole_radius, center, 64) for center in centers]
    levels = sorted({z for p in [outside, *holes] for z, _ in p})

    def at(p, z):
        i = bisect.bisect_left([v[0] for v in p], z)
        if i == 0:
            return p[0][1]
        if i == len(p):
            return p[-1][1]
        a, b = p[i - 1], p[i]
        return a[1] + (b[1] - a[1]) * (z - a[0]) / (b[0] - a[0])

    vertices, indices, triangles = [], {}, []

    def vertex(x, z):
        key = (round(x, 14), round(z, 14))
        if key not in indices:
            indices[key] = len(vertices)
            vertices.append(key)
        return indices[key]

    for low, high in zip(levels, levels[1:]):
        middle = (low + high) / 2
        bore = next((p for p in holes if p[0][0] < middle < p[-1][0]), None)
        inner_low, inner_high = (at(bore, low), at(bore, high)) if bore else (0, 0)
        outer_low, outer_high = at(outside, low), at(outside, high)
        for x0, x1, x2, x3 in [(-outer_low, -inner_low, -inner_high, -outer_high),
                               (inner_low, outer_low, outer_high, inner_high)]:
            poly = [vertex(x0, low), vertex(x1, low), vertex(x2, high), vertex(x3, high)]
            poly = list(dict.fromkeys(poly))
            for i in range(1, len(poly) - 1):
                triangles.append((poly[0], poly[i], poly[i + 1]))
    return vertices, triangles


def extrude_surface(vertices, triangles, depth):
    """Watertight extrusion with outward winding; include side walls at bores."""
    n = len(vertices)
    points = [(x, y, z) for y in (0.0, depth) for x, z in vertices]
    faces = [tuple(t) for t in triangles]
    faces += [tuple(i + n for i in reversed(t)) for t in triangles]
    edges = {}
    for tri in triangles:
        for a, b in zip(tri, (*tri[1:], tri[0])):
            key = tuple(sorted((a, b)))
            edges.setdefault(key, []).append((a, b))
    for uses in edges.values():
        if len(uses) == 1:
            a, b = uses[0]
            faces.append((a, a + n, b + n, b))
        elif len(uses) != 2:
            raise ValueError('circle panel triangulation is not manifold')
    return points, faces
