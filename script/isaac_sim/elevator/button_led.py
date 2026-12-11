"""Independent button LED sampling and colour-neutral emission masks."""
import colorsys
import hashlib
import json
import random
from pathlib import Path


def sample_led(seed, episode_id, button_key, policy):
    token = json.dumps([int(seed), int(episode_id), 'button_led', button_key], separators=(',', ':'))
    led_seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], 'big')
    rng = random.Random(led_seed)
    hsv = [rng.uniform(*policy['hsv'][k]) for k in ('h', 's', 'v')]
    srgb = colorsys.hsv_to_rgb(hsv[0] / 360., hsv[1], hsv[2])
    linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in srgb]
    return dict(seed=led_seed, hsv=hsv, srgb=list(srgb), linear_rgb=linear)


def neutral_mask(root, selection):
    """Preserve emission support/alpha; remove RGB tint without changing originals."""
    import numpy as np
    from PIL import Image
    source = Path(root) / selection['emission']['path']
    with Image.open(source) as image:
        rgba = np.asarray(image.convert('RGBA'), dtype=np.uint16)
    gray = ((rgba[..., :3].max(axis=-1) * rgba[..., 3] + 127) // 255).astype('uint8')
    if not gray.any():
        raise ValueError('empty emission mask')
    digest = hashlib.sha256(b'neutral-max-alpha-v1' + source.read_bytes()).hexdigest()
    rel = Path('_generated/button_led') / (digest + '.png')
    dest = Path(root) / rel
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.repeat(gray[..., None], 3, axis=-1)).save(dest)
    return rel.as_posix()


def readable_unlit_face(root, selection):
    """Bake contrasting, non-emissive glyphs into a cached copy of the base map."""
    import numpy as np
    from PIL import Image
    base_path = Path(root) / selection['base']['path']
    mask_path = Path(root) / selection['emission']['path']
    digest = hashlib.sha256(b'unlit-glyph-v1' + base_path.read_bytes() + mask_path.read_bytes()).hexdigest()
    relative = Path('_generated/button_faces') / (digest + '.png')
    dest = Path(root) / relative
    if not dest.exists():
        with Image.open(base_path) as im:
            base = np.asarray(im.convert('RGB'), dtype=float) / 255.
        with Image.open(mask_path) as im:
            rgba = np.asarray(im.convert('RGBA').resize((base.shape[1], base.shape[0])), dtype=float) / 255.
        mask = rgba[..., :3].max(axis=-1) * rgba[..., 3]
        background = base[mask < .1]
        luminance = float(np.median(background)) if background.size else float(np.median(base))
        ink = .08 if luminance > .5 else .9
        result = base * (1-mask[..., None]) + ink * mask[..., None]
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(result*255).astype('uint8')).save(dest)
    return relative.as_posix()
