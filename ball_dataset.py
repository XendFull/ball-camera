import cv2
import numpy as np


STYLES = ("plain", "tennis", "basketball", "soccer", "beach", "volleyball", "golf", "speckled")
LOOKALIKES = ("disc", "ring", "lid", "clock", "oval", "background")

_GOLDEN_RATIO = (1 + np.sqrt(5)) / 2
_PANEL_DIRECTIONS = np.float32([
    np.roll((0, a, b * _GOLDEN_RATIO), shift)
    for shift in range(3) for a in (-1, 1) for b in (-1, 1)
])
_PANEL_DIRECTIONS /= np.linalg.norm(_PANEL_DIRECTIONS, axis=1, keepdims=True)


def make_background(rng, size, references):
    noise = rng.normal(0, rng.uniform(0.8, 4.5), (size, size, 1)).astype(np.float32)
    if references and rng.random() < 0.48:
        sample = references[int(rng.integers(len(references)))]
        surface = cv2.resize(sample, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        tones = rng.integers(20, 245, size=(3, 3, 3)).astype(np.float32)
        surface = cv2.resize(tones, (size, size), interpolation=cv2.INTER_CUBIC)
        if rng.random() < 0.55:
            color = tuple(float(channel) for channel in rng.integers(20, 236, size=3))
            left, right = (int(v) for v in rng.integers(0, size, 2))
            cv2.line(surface, (0, left), (size - 1, right), color, int(rng.integers(1, 5)))
            if rng.random() < 0.45:
                cv2.line(surface, (left, 0), (right, size - 1), color, 2)
    return np.clip(surface + noise, 0, 255)


def sphere_material(rng, normals, style):
    rotation, _ = cv2.Rodrigues(rng.normal(0, 1.6, 3))
    x, y, z = np.moveaxis(normals @ rotation.astype(np.float32), -1, 0)
    texture = rng.normal(0, 2.4, x.shape).astype(np.float32)
    color = rng.integers(15, 247, size=3)
    material = np.broadcast_to(color, normals.shape).astype(np.float32).copy()

    if style == "tennis":
        material[:] = (39, 195, 169)
        seam = np.abs(x + 0.24 * np.cos(4.9 * y)) < 0.036
        material[seam] = (215, 229, 223)
        texture += rng.normal(0, 6, x.shape)
    elif style == "basketball":
        material[:] = (32, 105, 219)
        seam = (np.abs(x) < 0.029) | (np.abs(y + 0.29 * z**2) < 0.032) | (np.abs(z) < 0.025)
        material[seam] *= 0.27
        texture += rng.normal(0, 7, x.shape)
    elif style in ("soccer", "volleyball"):
        projections = normals @ rotation.astype(np.float32) @ _PANEL_DIRECTIONS.T
        strongest = projections.max(axis=-1)
        runner_up = np.partition(projections, -2, axis=-1)[..., -2]
        material[:] = (233, 237, 240)
        material[strongest - runner_up < 0.022] = (130, 142, 151)
        if style == "soccer":
            material[(strongest > 0.932) & (projections.argmax(axis=-1) % 3 != 1)] = (24, 27, 31)
        else:
            material[(projections.argmax(axis=-1) % 5 == 0)] = color
    elif style == "beach":
        longitude = np.arctan2(y, x)
        bands = ((longitude + np.pi) / (2 * np.pi) * 8).astype(np.int32) % 8
        palette = rng.integers(18, 244, size=(8, 3))
        palette[::2] = (235, 235, 235)
        material = palette[bands].astype(np.float32)
    elif style == "golf":
        material[:] = (235, 239, 237)
        dimples = ((x * 12 + 0.5) % 1 - 0.5)**2 + ((y * 12 + 0.5) % 1 - 0.5)**2
        texture -= 17 * np.exp(-14 * dimples)
    elif style == "speckled":
        material[:] = rng.integers(22, 110, size=3)
        mottling = np.sin(21 * x + 5 * np.sin(13 * y)) * np.sin(17 * z)
        texture += 15 * mottling + rng.normal(0, 6, x.shape)
    return material + texture[..., None]


def draw_sample(rng, image_size, style, references=()):
    size = image_size * 2
    surface = make_background(rng, size, references)
    center = size * (0.5 + rng.uniform(-0.06, 0.06, 2))
    radius = size * rng.uniform(0.35, 0.46)
    rows, columns = np.mgrid[:size, :size].astype(np.float32)
    x, y = (columns - center[0]) / radius, (rows - center[1]) / radius
    radius_squared = x * x + y * y
    opacity = np.clip((1.0 - radius_squared) * radius * 0.8 + 0.5, 0, 1)
    z = np.sqrt(np.maximum(0, 1.0 - radius_squared))
    normals = np.stack((x, y, z), axis=-1)

    if style in STYLES:
        material = sphere_material(rng, normals, style)
        source = rng.uniform((-0.8, -0.95, -0.24), (0.8, 0.85, 1.15)).astype(np.float32)
        source /= max(np.linalg.norm(source), 0.01)
        diffuse = np.maximum(normals @ source, 0)
        ambient = rng.uniform(0.22, 0.77)
        shading = ambient + rng.uniform(0.46, 0.96) * diffuse
        halfway = source + (0, 0, 1)
        halfway /= max(np.linalg.norm(halfway), 0.01)
        highlight = np.maximum(normals @ halfway, 0)**rng.uniform(6, 37) * rng.uniform(0, 56)
        reflected = (1 - z)**3 * rng.uniform(0, 12)
        foreground = material * shading[..., None] + (highlight + reflected)[..., None]
    else:
        color = rng.integers(15, 247, size=3).astype(np.float32)
        gradient = rng.uniform(-22, 22) * x + rng.uniform(-23, 23) * y
        grain = rng.normal(0, 4, x.shape)
        foreground = color + (gradient + grain)[..., None]
        if style == "background":
            opacity.fill(0)
        elif style == "ring":
            opacity *= np.clip((radius_squared - rng.uniform(0.51, 0.80)) * radius, 0, 1)
        elif style == "lid":
            lip = np.abs(np.sqrt(radius_squared) - 0.92) < 0.041
            foreground[lip] *= rng.uniform(0.48, 0.85)
        elif style == "clock":
            angle = rng.uniform(-np.pi, np.pi)
            ticks = (np.abs(np.sin(6 * np.arctan2(y, x))) < 0.20) & (radius_squared > 0.68)
            minute = (np.abs(x * np.sin(angle) - y * np.cos(angle)) < 0.045) & (radius_squared < 0.65)
            hour = (np.abs(x * np.cos(angle) + y * np.sin(angle)) < 0.060) & (radius_squared < 0.33)
            foreground[ticks | minute | hour] *= 0.18
        elif style == "oval":
            opacity = np.clip((1 - x * x - y * y * rng.uniform(1.5, 2.6)) * radius, 0, 1)

    if style != "background" and rng.random() < 0.65:
        shadow = np.exp(-((x - rng.uniform(-0.33, 0.4)) / 0.95)**2 - ((y - 0.78) / 0.44)**2)
        surface *= 1 - shadow[..., None] * rng.uniform(0.16, 0.48)
    composite = surface * (1 - opacity[..., None]) + foreground * opacity[..., None]
    image = np.clip(composite, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        image = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.5, 1.65))
    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)


def general_ball_examples(image_size, backgrounds, examples=720, seed=1058):
    rng = np.random.default_rng(seed)
    categories = {"background": LOOKALIKES, "ball": STYLES}
    return {
        label: [draw_sample(rng, image_size, styles[index % len(styles)], backgrounds)
                for index in range(examples)]
        for label, styles in categories.items()
    }
