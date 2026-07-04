# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```powershell
# Run dev server
.venv\Scripts\python app.py          # http://localhost:5000

# Batch-generate all preset gradients (outputs PNGs to repo root)
.venv\Scripts\python gen_gradients.py

# Install deps into the project venv
.venv\Scripts\pip install flask numpy pillow gunicorn
```

No test suite exists yet.

## Architecture

Two independent programs share the gradient algorithm:

**`gen_gradients.py`** — standalone batch generator. Runs once, writes PNGs to disk. No Flask dependency. Contains the canonical `make_5pt_gradient` implementation plus `make_gradient` (multi-blob variant), and the full color palette data (`SINGLE`, `COMBOS`).

**`app.py` + `static/` + `templates/`** — Flask web UI. `make_5pt_gradient` is re-implemented in `app.py` with an extra `positions` parameter (normalized `[0,1]` coords) instead of random placement. The same algorithm is also re-implemented in JS (`static/app.js`) for the live canvas preview.

### Gradient algorithm (shared across all three implementations)

Power-weighted Gaussian blending with `POWER = 3.0`. Each of 5 color points gets a Gaussian weight `w = exp(-dist²/2σ²)`, raised to the 3rd power so each blob dominates its spatial zone. Weights are normalized, then colors are blended. Grain is then applied on top.

### Grain / noise parameters

Four knobs, mirrored in `app.py` (`_noise_field` / `_apply_noise`) and `static/app.js` (`buildGrainField` / `blendPixel` / `sampleNoise`):

- **intensity** (`noise`, std 0–50) — base amount.
- **distribution** (`noiseDist`): `gaussian` (default), `uniform` (scaled ×√3 to match gaussian energy), `saltpepper` (sparse ±255 specks, density from intensity).
- **grain size** (`noiseSize`, 1–8 export px) — noise generated at 1/size resolution and nearest-neighbour upscaled for coarse grain. In the preview the block size is rescaled by `previewW / exportWidth` so it looks like the export.
- **monochrome** (`noiseMono`) — one shared value per pixel (film grain) vs independent per channel (color speckle).
- **blend** (`noiseBlend`): `add` (default), `overlay` (contrast-preserving, grain centered at 0.5), `multiply` (darken-only via `1 - |grain|/255`).

Defaults (gaussian / size 1 / colored / additive) are **bit-identical** to the pre-noise-params render. Preview grain is unseeded (random per render), so it matches the export in character, not pixel-for-pixel — same as before.

### Export flow

Client sends JSON `{colors, positions, noise, width, height, seed}` → `POST /export` → numpy renders at full resolution → PNG encoded as base64 → returned as JSON `{data: "..."}` → JS decodes with `atob()` + `Uint8Array` → `Blob` → `URL.createObjectURL` → download.

Client picks a base preset size (grouped: square / social / classic ratios / A4-A3 print) times an export scale (×1–×4); the scaled size is what's sent. Both sides enforce `MAX_EXPORT_PIXELS` (80 MP) — client disables the button, server returns 400. The server renders in float32 horizontal strips (`STRIP_PIXELS` rows at a time) so peak memory is bounded at any size; the cap exists for PNG/base64 response size, not render memory. Note: `gen_gradients.py` still has the original full-frame float64 implementation (fine for its preset sizes).

**Why base64 JSON instead of binary response:** Werkzeug's dev server has issues streaming large binary responses to Chrome's XHR/fetch, causing `net::ERR_FAILED 200`. Base64 JSON sidesteps this reliably.

### Live preview

Pure JS canvas renderer in `static/app.js`. Uses normalized positions and the same power-weighted Gaussian math, with aspect correction matching the server (`sigma` scales with `max(width, height)`). Grain uses Box-Muller gaussian approximation (not seeded — preview grain is random per render). Updates are debounced 80ms.

The preview canvas matches the export aspect ratio, longest side capped at 600px (`PREVIEW_MAX`). Point count is variable (2–8, `MIN_POINTS`/`MAX_POINTS`); the server already handles N points. Points are draggable DOM handles (`#handles` overlay, percent-positioned); dragging renders at quarter resolution without grain (`fastRender`), full quality on release. Scroll wheel on a handle adjusts that point's sigma. Settings are shareable via URL query params (`c`, `p`, `n`, `w`, `h`, `s`), parsed on load.

## Deployment

`Procfile` targets Render (`gunicorn app:app`). PythonAnywhere also works (see README).
