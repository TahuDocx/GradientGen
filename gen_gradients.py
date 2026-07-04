"""
Noisy Mesh Gradient Generator
Run: py -3 gen_gradients.py
Outputs PNGs to the same directory as this script.
"""
import numpy as np
from PIL import Image
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
SIZE = 2400


def make_gradient(blob_colors, bg_color, n_blobs, noise_std, seed, dark_mode=False):
    rng = np.random.default_rng(seed)
    H = W = SIZE

    if dark_mode:
        canvas = np.array(bg_color, dtype=np.float64).reshape(1, 1, 3) * np.ones((H, W, 3))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        for _ in range(n_blobs):
            cx = rng.uniform(0.05, 0.95) * W
            cy = rng.uniform(0.05, 0.95) * H
            sigma = rng.uniform(0.20, 0.55) * SIZE
            color = np.array(rng.choice(blob_colors), dtype=np.float64)
            strength = rng.uniform(0.6, 1.0)
            w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)) * strength
            canvas += w[:, :, np.newaxis] * color
    else:
        canvas = np.zeros((H, W, 3), dtype=np.float64)
        weight_sum = np.zeros((H, W), dtype=np.float64)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        for _ in range(n_blobs):
            cx = rng.uniform(0.0, 1.0) * W
            cy = rng.uniform(0.0, 1.0) * H
            sigma = rng.uniform(0.25, 0.70) * SIZE
            color = np.array(rng.choice(blob_colors), dtype=np.float64)
            w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
            canvas += w[:, :, np.newaxis] * color
            weight_sum += w
        weight_sum = np.maximum(weight_sum, 1e-10)
        canvas /= weight_sum[:, :, np.newaxis]

    grain = rng.normal(0, noise_std, (H, W, 3))
    canvas = np.clip(canvas + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(canvas, "RGB")


def make_5pt_gradient(shades, noise_std, seed):
    """
    Places exactly 5 blobs — one per shade — at random positions.
    Power-weighted interpolation (p=3) makes each blob dominate its own zone,
    so distinct color regions are clearly visible rather than averaging to one hue.
    """
    rng = np.random.default_rng(seed)
    H = W = SIZE
    POWER = 3.0  # higher = sharper blob territory, more distinct regions

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)

    # Collect raw gaussian weights per blob
    raw_weights = []
    colors = []
    for shade in shades:
        cx = rng.uniform(0.08, 0.92) * W
        cy = rng.uniform(0.08, 0.92) * H
        sigma = rng.uniform(0.22, 0.42) * SIZE
        w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        raw_weights.append(w)
        colors.append(np.array(shade, dtype=np.float64))

    # Sharpen weights so dominant blob wins its zone
    powered = [w ** POWER for w in raw_weights]
    weight_sum = np.maximum(sum(powered), 1e-10)

    canvas = np.zeros((H, W, 3), dtype=np.float64)
    for w_p, c in zip(powered, colors):
        canvas += (w_p / weight_sum)[:, :, np.newaxis] * c

    grain = rng.normal(0, noise_std, (H, W, 3))
    canvas = np.clip(canvas + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(canvas, "RGB")


# ── Single-color families ──────────────────────────────────────────────────────
SINGLE = {
    "blue": {
        "light": [(15, 85, 220), (30, 130, 255), (70, 160, 255), (100, 180, 255), (0, 50, 180), (10, 70, 200)],
        "dark_blobs": [(15, 85, 220), (30, 130, 255), (70, 160, 255), (100, 180, 255)],
        "bg": (0, 4, 18),
    },
    "purple": {
        "light": [(110, 0, 200), (160, 30, 240), (200, 80, 255), (180, 100, 255), (130, 20, 210), (220, 120, 255)],
        "dark_blobs": [(110, 0, 200), (160, 30, 240), (200, 80, 255), (130, 20, 210)],
        "bg": (8, 0, 18),
    },
    "red": {
        "light": [(220, 0, 40), (255, 30, 60), (255, 80, 90), (200, 20, 50), (255, 120, 120), (180, 0, 30)],
        "dark_blobs": [(220, 0, 40), (255, 30, 60), (255, 80, 90), (200, 20, 50)],
        "bg": (18, 0, 4),
    },
    "orange": {
        "light": [(255, 100, 0), (255, 150, 30), (255, 180, 80), (240, 120, 20), (220, 70, 0), (255, 200, 100)],
        "dark_blobs": [(255, 100, 0), (255, 150, 30), (240, 120, 20), (220, 70, 0)],
        "bg": (18, 8, 0),
    },
    "yellow": {
        "light": [(255, 220, 0), (255, 240, 40), (255, 255, 120), (240, 200, 0), (220, 200, 10), (255, 230, 80)],
        "dark_blobs": [(255, 220, 0), (255, 240, 40), (240, 200, 0), (220, 190, 0)],
        "bg": (18, 16, 0),
    },
    "green": {
        "light": [(0, 180, 80), (0, 220, 100), (60, 255, 130), (0, 200, 90), (0, 150, 60), (100, 255, 160)],
        "dark_blobs": [(0, 180, 80), (0, 220, 100), (0, 150, 60), (60, 200, 100)],
        "bg": (0, 10, 4),
    },
    "pink": {
        "light": [(255, 0, 120), (255, 80, 160), (255, 140, 190), (240, 60, 140), (200, 0, 90), (255, 180, 220)],
        "dark_blobs": [(255, 0, 120), (255, 80, 160), (240, 60, 140), (200, 0, 90)],
        "bg": (18, 0, 12),
    },
    "teal": {
        "light": [(0, 180, 180), (0, 220, 220), (60, 240, 240), (0, 170, 170), (0, 140, 150), (120, 255, 255)],
        "dark_blobs": [(0, 180, 180), (0, 220, 220), (0, 170, 170), (0, 140, 150)],
        "bg": (0, 14, 14),
    },
}

# ── Mix & match combos — 5 distinct shades per combo (dark→mid→light across 2 colors) ──
# Each tuple is one blob's color: [very-dark-A, dark-A, mid-crossover, bright-B, light-B]
COMBOS = {
    # Shades ordered dark→light across both colors, wide contrast spread
    "yellow_green": [
        (4,   12,   0),   # near-black green
        (0,  160,  20),   # deep vibrant green
        (100, 220,   0),  # lime (crossover)
        (255, 210,   0),  # golden yellow
        (255, 255, 210),  # near-white cream
    ],
    "blue_purple": [
        (0,   4,  40),    # near-black navy
        (10,  55, 210),   # royal blue
        (80,  80, 255),   # bright periwinkle
        (170,  10, 240),  # vivid violet
        (225, 180, 255),  # soft lavender
    ],
    "red_orange": [
        (35,   0,   0),   # near-black red
        (200,   0,  20),  # deep crimson
        (255,  50,  10),  # vivid red-orange
        (255, 130,   0),  # pure orange
        (255, 220, 160),  # warm peach
    ],
    "pink_purple": [
        (30,   0,  45),   # near-black indigo
        (140,   0, 200),  # deep violet
        (200,  40, 230),  # orchid purple
        (255,  10, 140),  # vivid hot pink
        (255, 195, 230),  # pale blush
    ],
    "teal_blue": [
        (0,   20,  25),   # near-black teal
        (0,  155, 175),   # deep ocean teal
        (0,  220, 230),   # bright cyan
        (10,  75, 235),   # cobalt blue
        (175, 210, 255),  # soft sky blue
    ],
    "orange_yellow": [
        (45,   8,   0),   # near-black burnt
        (220,  70,   0),  # deep orange
        (255, 145,   0),  # amber
        (255, 220,   0),  # vivid gold
        (255, 250, 200),  # near-white cream
    ],
    "green_teal": [
        (0,   30,  10),   # near-black forest
        (0,  155,  45),   # rich emerald
        (0,  210, 120),   # jade
        (0,  190, 190),   # deep teal
        (160, 255, 250),  # aqua mint
    ],
    "red_pink": [
        (40,   0,   8),   # near-black burgundy
        (210,   0,  25),  # deep crimson
        (255,  40,  70),  # vivid rose
        (255,   0, 140),  # vivid hot pink
        (255, 180, 200),  # pale blush
    ],
    "blue_teal": [
        (0,   4,  35),    # near-black navy
        (10,  60, 215),   # rich blue
        (0,  145, 230),   # sky blue
        (0,  200, 200),   # bright teal
        (185, 250, 245),  # pale mint
    ],
    "purple_pink": [
        (20,   0,  40),   # near-black violet
        (145,   0, 215),  # deep purple
        (210,   0, 190),  # vivid magenta
        (255,   0, 130),  # hot pink
        (255, 175, 215),  # pale rose
    ],
}

# ── Variation templates for single-color families ─────────────────────────────
SINGLE_VARS = [
    (True,  3, 20,  0),
    (False, 5, 15, 100),
    (True,  4, 25, 200),
    (False, 4, 12, 300),
    (True,  2, 18, 400),
    (False, 6, 20, 500),
    (True,  3, 30, 600),
    (False, 5, 10, 700),
    (True,  4, 22, 800),
    (False, 7, 18, 900),
]

# ── Noise levels for combo variations (10 seeds × varying noise) ───────────────
COMBO_NOISE = [18, 14, 22, 12, 20, 16, 28, 10, 24, 16]

total = len(SINGLE) * len(SINGLE_VARS) + len(COMBOS) * 10
done = 0

# Generate single-color families
for fname, fdata in SINGLE.items():
    for idx, (dark, n_blobs, noise, offset) in enumerate(SINGLE_VARS, start=1):
        seed = (hash(fname) & 0xFFFF) + offset
        colors = fdata["dark_blobs"] if dark else fdata["light"]
        img = make_gradient(
            blob_colors=colors,
            bg_color=fdata["bg"],
            n_blobs=n_blobs,
            noise_std=noise,
            seed=seed,
            dark_mode=dark,
        )
        filename = f"{fname}_{idx:02d}.png"
        img.save(os.path.join(OUTPUT_DIR, filename))
        done += 1
        print(f"[{done}/{total}] {filename}")

# Generate 5-point combo gradients
for fname, shades in COMBOS.items():
    for idx in range(1, 11):
        seed = (hash(fname) & 0xFFFF) + idx * 97
        noise = COMBO_NOISE[idx - 1]
        img = make_5pt_gradient(shades=shades, noise_std=noise, seed=seed)
        filename = f"{fname}_{idx:02d}.png"
        img.save(os.path.join(OUTPUT_DIR, filename))
        done += 1
        print(f"[{done}/{total}] {filename}")

print("Done.")
