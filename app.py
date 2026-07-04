from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

POWER = 3.0
MAX_EXPORT_PIXELS = 80_000_000  # limited by PNG/base64 response size, not render memory
STRIP_PIXELS = 4_000_000  # rows per strip — bounds peak memory regardless of image size


def hex_to_rgb(hex_color):
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def _noise_field(rng, h, w, std, dist, size, mono):
    """
    float32 grain field of shape (h, w, 3), in [0..255] value units.

    - dist: 'gaussian' | 'uniform' | 'saltpepper' (uniform/s&p matched to the
      same energy as gaussian so the intensity slider stays meaningful).
    - size: block edge in pixels; >1 generates coarse grain and nearest-upscales.
    - mono: one shared value per pixel (film grain) vs independent per channel.

    NOTE: with strip rendering the block grid restarts at each strip top, so a
    coarse-grain block can be clipped at a strip boundary. It's random noise, so
    this is not visible; only relevant if the algorithm is ever changed.
    """
    ch = 1 if mono else 3
    lh = max(1, -(-h // size))
    lw = max(1, -(-w // size))
    shape = (lh, lw, ch)

    if dist == 'uniform':
        g = (rng.random(shape, dtype=np.float32) * 2.0 - 1.0) * (std * 1.7320508)
    elif dist == 'saltpepper':
        g = np.zeros(shape, dtype=np.float32)
        r = rng.random(shape, dtype=np.float32)
        density = min(1.0, std / 128.0) * 0.5
        g[r < density / 2.0] = -255.0
        g[r > 1.0 - density / 2.0] = 255.0
    else:  # gaussian
        g = rng.standard_normal(shape, dtype=np.float32) * std

    if size > 1:
        g = np.repeat(np.repeat(g, size, axis=0), size, axis=1)[:h, :w]
    if mono:
        g = np.repeat(g, 3, axis=2)
    return g


def _apply_noise(acc, g, blend):
    """Blend grain field g into float32 image acc (0..255) in place-ish."""
    if blend == 'multiply':
        np.abs(g, out=g)
        np.minimum(g, 255.0, out=g)
        acc *= (1.0 - g / 255.0)
        return acc
    if blend == 'overlay':
        a = acc / 255.0
        b = np.clip(0.5 + g / 510.0, 0.0, 1.0)  # center grain at 0.5
        return np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b)) * 255.0
    acc += g  # additive
    return acc


def make_5pt_gradient(colors, positions, noise_std, width, height, seed,
                      dist='gaussian', size=1, mono=False, blend='add'):
    """
    positions: list of [cx_norm, cy_norm, sigma_norm] in [0,1] range.
    Replicates gen_gradients.py make_5pt_gradient with explicit positions.

    Renders in float32 horizontal strips so peak memory stays bounded at any
    image size (the old full-frame float64 version needed ~150 bytes/pixel).
    With the default noise params (gaussian/size1/colored/add) the grain is
    bit-identical to the previous version.
    """
    rng = np.random.default_rng(seed)
    out = np.empty((height, width, 3), dtype=np.uint8)
    xs = np.arange(width, dtype=np.float32)
    m = float(max(width, height))
    strip = max(1, STRIP_PIXELS // max(width, 1))
    size = max(1, int(size))

    for y0 in range(0, height, strip):
        y1 = min(height, y0 + strip)
        xx = xs[None, :]
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]

        powered = []
        wsum = np.zeros((y1 - y0, width), dtype=np.float32)
        for (cx_n, cy_n, sigma_n) in positions:
            cx = cx_n * width
            cy = cy_n * height
            sigma = sigma_n * m
            w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
            np.power(w, POWER, out=w)
            powered.append(w)
            wsum += w
        np.maximum(wsum, 1e-10, out=wsum)

        acc = np.zeros((y1 - y0, width, 3), dtype=np.float32)
        for w, color in zip(powered, colors):
            w /= wsum
            for ch in range(3):
                acc[..., ch] += w * color[ch]

        if noise_std > 0:
            g = _noise_field(rng, y1 - y0, width, noise_std, dist, size, mono)
            acc = _apply_noise(acc, g, blend)
        np.clip(acc, 0, 255, out=acc)
        out[y0:y1] = acc.astype(np.uint8)

    return Image.fromarray(out, 'RGB')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/export', methods=['POST'])
def export():
    try:
        data = request.get_json()
        colors = [hex_to_rgb(c) for c in data['colors']]
        positions = data['positions']
        noise = float(data.get('noise', 18))
        width = int(data.get('width', 2400))
        height = int(data.get('height', 2400))
        seed = int(data.get('seed', 0))
        dist = str(data.get('noiseDist', 'gaussian'))
        size = max(1, min(8, int(data.get('noiseSize', 1))))
        mono = bool(data.get('noiseMono', False))
        blend = str(data.get('noiseBlend', 'add'))

        if dist not in ('gaussian', 'uniform', 'saltpepper'):
            dist = 'gaussian'
        if blend not in ('add', 'overlay', 'multiply'):
            blend = 'add'
        if width < 1 or height < 1 or width * height > MAX_EXPORT_PIXELS:
            return {'error': f'Size {width}x{height} exceeds {MAX_EXPORT_PIXELS} pixel cap'}, 400

        img = make_5pt_gradient(colors, positions, noise, width, height, seed,
                               dist=dist, size=size, mono=mono, blend=blend)

        buf = io.BytesIO()
        img.save(buf, format='PNG')
        png_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        return jsonify({'data': png_b64})
    except Exception as e:
        app.logger.exception('Export failed')
        return {'error': str(e)}, 500


if __name__ == '__main__':
    app.run(debug=True)
