# GradientGen

Interactive noisy mesh gradient designer. Pick 5 colors, randomize positions, tweak noise, export high-res PNG.

## How it works

Live preview renders client-side on a Canvas using the same power-weighted Gaussian algorithm as `gen_gradients.py`. Export sends parameters to Flask + NumPy/Pillow for a full-resolution PNG.

## Local setup

```bash
pip install flask numpy pillow gunicorn
py -3 app.py
# → http://localhost:5000
```

## File structure

```
GradientGen/
  app.py              Flask app (GET /, POST /export)
  gen_gradients.py    Batch generator (standalone)
  requirements.txt
  Procfile
  templates/
    index.html
  static/
    style.css
    app.js
```

## Deploy

### Render (auto-deploy from GitHub)

1. Push to GitHub
2. Render → New Web Service → connect repo
3. Build: `pip install -r requirements.txt`
4. Start: `gunicorn app:app`

> Cold start ~30 s after 15 min idle.

### PythonAnywhere (always-on)

1. Bash console → `git clone <your-repo>`
2. `pip install --user flask numpy pillow`
3. Web tab → Add Flask app → point to `app.py`
4. Reload

## Export API

`POST /export` accepts JSON:

```json
{
  "colors":    ["#hex", "#hex", "#hex", "#hex", "#hex"],
  "positions": [[cx, cy, sigma], [cx, cy, sigma], [cx, cy, sigma], [cx, cy, sigma], [cx, cy, sigma]],
  "noise":     18,
  "width":     2400,
  "height":    2400,
  "seed":      42
}
```

All position values are normalized `[0, 1]`. Returns `image/png`.
