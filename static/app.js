const POWER = 3.0;
const MIN_POINTS = 2;
const MAX_POINTS = 8;
const MIN_SIGMA = 0.04;
const MAX_SIGMA = 0.75;
const PREVIEW_MAX = 600;   // longest side of the preview canvas, in px
const FAST_SCALE = 0.25;   // resolution factor while dragging
const MAX_EXPORT_PIXELS = 80_000_000; // limited by PNG/base64 response size

const state = {
  colors: ['#0d1b6e', '#1e3a8a', '#6d28d9', '#db2777', '#f59e0b'],
  positions: [],
  noise: 18,
  noiseDist: 'gaussian',   // gaussian | uniform | saltpepper
  noiseSize: 1,            // grain block edge, export px (1-8)
  noiseMono: false,        // shared value across channels vs per-channel
  noiseBlend: 'add',       // add | overlay | multiply
  exportWidth: 2400,
  exportHeight: 2400,
  exportScale: 1,
  seed: Math.floor(Math.random() * 100000),
  showHandles: true,
};

// ── Helpers ────────────────────────────────────────────────────────────────────

function hexToRgb(hex) {
  const h = hex.replace('#', '');
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function randomHex() {
  return '#' + Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, '0');
}

function randomPosition() {
  return [
    0.08 + Math.random() * 0.84,
    0.08 + Math.random() * 0.84,
    0.22 + Math.random() * 0.20,
  ];
}

function randomPositions() {
  state.positions = state.colors.map(randomPosition);
  rerollSeed();
}

function rerollSeed() {
  state.seed = Math.floor(Math.random() * 100000);
  const el = document.getElementById('seed');
  if (el) el.value = state.seed;
}

// Simple gaussian approximation via Box-Muller
function gaussianNoise(std) {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v) * std;
}

// ── Noise (mirrors app.py _noise_field / _apply_noise) ──────────────────────────

// One grain sample in [0..255] value units for the given distribution.
function sampleNoise(std, dist) {
  if (dist === 'uniform') return (Math.random() * 2 - 1) * std * 1.7320508;
  if (dist === 'saltpepper') {
    const density = Math.min(1, std / 128) * 0.5;
    const r = Math.random();
    if (r < density / 2) return -255;
    if (r > 1 - density / 2) return 255;
    return 0;
  }
  return gaussianNoise(std); // gaussian
}

// Blocky grain field for a W×H buffer. blockPx is scaled from export px so the
// preview grain looks like the export's. Returns { field, ch }.
function buildGrainField(W, H, std, dist, blockPx, mono) {
  const ch = mono ? 1 : 3;
  const field = new Float32Array(W * H * ch);
  const bw = Math.ceil(W / blockPx);
  const bh = Math.ceil(H / blockPx);
  for (let by = 0; by < bh; by++) {
    const y0 = by * blockPx, y1 = Math.min(H, y0 + blockPx);
    for (let bx = 0; bx < bw; bx++) {
      const x0 = bx * blockPx, x1 = Math.min(W, x0 + blockPx);
      for (let c = 0; c < ch; c++) {
        const v = sampleNoise(std, dist);
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) field[(y * W + x) * ch + c] = v;
        }
      }
    }
  }
  return { field, ch };
}

function blendPixel(base, g, blend) {
  if (blend === 'multiply') return base * (1 - Math.min(255, Math.abs(g)) / 255);
  if (blend === 'overlay') {
    const a = base / 255;
    const bb = Math.min(1, Math.max(0, 0.5 + g / 510));
    const o = a < 0.5 ? 2 * a * bb : 1 - 2 * (1 - a) * (1 - bb);
    return o * 255;
  }
  return base + g; // add
}

// ── Renderer ───────────────────────────────────────────────────────────────────

// Renders into a 2d context at W×H. Matches app.py: distances live in pixel
// space where sigma is scaled by max(width, height), so non-square previews
// blend identically to the export.
function renderPixels(ctx, W, H, noiseStd) {
  const imageData = ctx.createImageData(W, H);
  const data = imageData.data;

  const rgbs = state.colors.map(hexToRgb);
  const pts = state.positions;
  const n = pts.length;

  // Aspect correction: normalized deltas scaled to units of the longest side
  const M = Math.max(state.exportWidth, state.exportHeight);
  const ax = state.exportWidth / M;
  const ay = state.exportHeight / M;

  const powered = new Array(n);

  // Grain field, block size scaled from export px to this buffer's px
  let grain = null;
  if (noiseStd > 0) {
    const blockPx = Math.max(1, Math.round(state.noiseSize * W / state.exportWidth));
    grain = buildGrainField(W, H, noiseStd, state.noiseDist, blockPx, state.noiseMono);
  }
  const blend = state.noiseBlend;

  for (let y = 0; y < H; y++) {
    const ny = y / H;
    for (let x = 0; x < W; x++) {
      const nx = x / W;

      let wsum = 0;
      for (let i = 0; i < n; i++) {
        const dx = (nx - pts[i][0]) * ax;
        const dy = (ny - pts[i][1]) * ay;
        const sigma = pts[i][2];
        const w = Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
        const wp = w * w * w; // POWER = 3
        powered[i] = wp;
        wsum += wp;
      }
      if (wsum < 1e-10) wsum = 1e-10;

      let r = 0, g = 0, b = 0;
      for (let i = 0; i < n; i++) {
        const w = powered[i] / wsum;
        r += w * rgbs[i][0];
        g += w * rgbs[i][1];
        b += w * rgbs[i][2];
      }

      const idx = (y * W + x) * 4;
      if (grain) {
        const gi = (y * W + x) * grain.ch;
        const gr = grain.field[gi];
        const gg = grain.ch === 1 ? gr : grain.field[gi + 1];
        const gb = grain.ch === 1 ? gr : grain.field[gi + 2];
        r = blendPixel(r, gr, blend);
        g = blendPixel(g, gg, blend);
        b = blendPixel(b, gb, blend);
      }
      data[idx]     = Math.min(255, Math.max(0, r));
      data[idx + 1] = Math.min(255, Math.max(0, g));
      data[idx + 2] = Math.min(255, Math.max(0, b));
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(imageData, 0, 0);
}

function render() {
  const canvas = document.getElementById('preview');
  renderPixels(canvas.getContext('2d'), canvas.width, canvas.height, state.noise);
}

// Low-res, grain-free render upscaled onto the preview — used during drags
const fastCanvas = document.createElement('canvas');
let rafPending = false;

function fastRender() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => {
    rafPending = false;
    const canvas = document.getElementById('preview');
    const fw = Math.max(80, Math.round(canvas.width * FAST_SCALE));
    const fh = Math.max(80, Math.round(canvas.height * FAST_SCALE));
    fastCanvas.width = fw;
    fastCanvas.height = fh;
    renderPixels(fastCanvas.getContext('2d'), fw, fh, 0);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(fastCanvas, 0, 0, canvas.width, canvas.height);
  });
}

// Debounce so slider drags don't queue up renders
let renderTimer = null;
function scheduleRender() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(render, 80);
}

// ── Preview sizing ─────────────────────────────────────────────────────────────

// Preview matches export aspect ratio, longest side capped at PREVIEW_MAX
function resizePreview() {
  const canvas = document.getElementById('preview');
  const w = state.exportWidth;
  const h = state.exportHeight;
  if (w >= h) {
    canvas.width = PREVIEW_MAX;
    canvas.height = Math.max(1, Math.round(PREVIEW_MAX * h / w));
  } else {
    canvas.height = PREVIEW_MAX;
    canvas.width = Math.max(1, Math.round(PREVIEW_MAX * w / h));
  }
}

// ── Point handles ──────────────────────────────────────────────────────────────

function buildHandles() {
  const layer = document.getElementById('handles');
  layer.innerHTML = '';
  state.positions.forEach((pos, i) => {
    const dot = document.createElement('div');
    dot.className = 'handle';
    dot.dataset.index = i;
    dot.style.left = (pos[0] * 100) + '%';
    dot.style.top = (pos[1] * 100) + '%';
    dot.style.background = state.colors[i];
    attachHandleEvents(dot, i);
    layer.appendChild(dot);
  });
  layer.style.display = state.showHandles ? '' : 'none';
}

function updateHandle(i) {
  const dot = document.querySelector(`.handle[data-index="${i}"]`);
  if (!dot) return;
  dot.style.left = (state.positions[i][0] * 100) + '%';
  dot.style.top = (state.positions[i][1] * 100) + '%';
  dot.style.background = state.colors[i];
}

function attachHandleEvents(dot, i) {
  dot.addEventListener('pointerdown', e => {
    e.preventDefault();
    dot.setPointerCapture(e.pointerId);
    dot.classList.add('dragging');

    const canvas = document.getElementById('preview');

    const onMove = ev => {
      const rect = canvas.getBoundingClientRect();
      const nx = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
      const ny = Math.min(1, Math.max(0, (ev.clientY - rect.top) / rect.height));
      state.positions[i][0] = nx;
      state.positions[i][1] = ny;
      updateHandle(i);
      fastRender();
    };

    const onUp = ev => {
      dot.classList.remove('dragging');
      dot.releasePointerCapture(ev.pointerId);
      dot.removeEventListener('pointermove', onMove);
      dot.removeEventListener('pointerup', onUp);
      dot.removeEventListener('pointercancel', onUp);
      render(); // full-quality snap
    };

    dot.addEventListener('pointermove', onMove);
    dot.addEventListener('pointerup', onUp);
    dot.addEventListener('pointercancel', onUp);
  });

  // Scroll wheel on a point resizes its blob (sigma)
  dot.addEventListener('wheel', e => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.07 : 1 / 1.07;
    const sigma = state.positions[i][2] * factor;
    state.positions[i][2] = Math.min(MAX_SIGMA, Math.max(MIN_SIGMA, sigma));
    fastRender();
    scheduleRender();
  }, { passive: false });
}

// ── Color pickers (dynamic count) ──────────────────────────────────────────────

function buildColorPickers() {
  const wrap = document.getElementById('color-pickers');
  wrap.innerHTML = '';
  state.colors.forEach((c, i) => {
    const input = document.createElement('input');
    input.type = 'color';
    input.className = 'color-picker';
    input.value = c;
    input.addEventListener('input', e => {
      state.colors[i] = e.target.value;
      updateHandle(i);
      scheduleRender();
    });
    wrap.appendChild(input);
  });
  document.getElementById('point-count').textContent = state.colors.length;
}

function setPointCount(n) {
  n = Math.min(MAX_POINTS, Math.max(MIN_POINTS, n));
  while (state.colors.length < n) {
    state.colors.push(randomHex());
    state.positions.push(randomPosition());
  }
  state.colors.length = n;
  state.positions.length = n;
  buildColorPickers();
  buildHandles();
  scheduleRender();
}

// ── Share via URL ──────────────────────────────────────────────────────────────

function settingsToQuery() {
  const p = state.positions
    .map(t => t.map(v => v.toFixed(4)).join(','))
    .join(';');
  const q = new URLSearchParams({
    c: state.colors.map(c => c.replace('#', '')).join(','),
    p: p,
    n: state.noise,
    nd: state.noiseDist,
    nz: state.noiseSize,
    nm: state.noiseMono ? 1 : 0,
    nb: state.noiseBlend,
    w: state.exportWidth,
    h: state.exportHeight,
    x: state.exportScale,
    s: state.seed,
  });
  return q.toString();
}

function loadFromQuery() {
  const q = new URLSearchParams(location.search);
  if (!q.has('c') || !q.has('p')) return false;
  try {
    const colors = q.get('c').split(',').map(c => '#' + c);
    const positions = q.get('p').split(';').map(t => t.split(',').map(Number));
    if (colors.length < MIN_POINTS || colors.length !== positions.length) return false;
    if (positions.some(t => t.length !== 3 || t.some(isNaN))) return false;
    state.colors = colors;
    state.positions = positions;
    if (q.has('n')) state.noise = Number(q.get('n')) || 0;
    if (q.has('nd') && ['gaussian', 'uniform', 'saltpepper'].includes(q.get('nd'))) {
      state.noiseDist = q.get('nd');
    }
    if (q.has('nz')) state.noiseSize = Math.min(8, Math.max(1, Number(q.get('nz')) || 1));
    if (q.has('nm')) state.noiseMono = q.get('nm') === '1';
    if (q.has('nb') && ['add', 'overlay', 'multiply'].includes(q.get('nb'))) {
      state.noiseBlend = q.get('nb');
    }
    if (q.has('w')) state.exportWidth = Number(q.get('w')) || 2400;
    if (q.has('h')) state.exportHeight = Number(q.get('h')) || 2400;
    if (q.has('x')) state.exportScale = Math.min(4, Math.max(1, Number(q.get('x')) || 1));
    if (q.has('s')) state.seed = Number(q.get('s')) || 0;
    return true;
  } catch {
    return false;
  }
}

function copyShareLink() {
  const url = location.origin + location.pathname + '?' + settingsToQuery();
  navigator.clipboard.writeText(url).then(
    () => setStatus('Link copied to clipboard.'),
    () => setStatus('Copy failed — clipboard blocked.')
  );
}

// ── Export ─────────────────────────────────────────────────────────────────────

function finalExportSize() {
  return {
    w: state.exportWidth * state.exportScale,
    h: state.exportHeight * state.exportScale,
  };
}

// Shows the effective export dimensions; disables export past the pixel cap
function updateExportInfo() {
  const { w, h } = finalExportSize();
  const info = document.getElementById('export-size-info');
  const overCap = w * h > MAX_EXPORT_PIXELS;
  info.textContent = `→ ${w} × ${h}`;
  info.classList.toggle('over-cap', overCap);
  document.getElementById('export-btn').disabled = overCap;
  setStatus(overCap
    ? `Too large: ${(w * h / 1e6).toFixed(0)} MP exceeds ${MAX_EXPORT_PIXELS / 1e6} MP cap — lower the scale.`
    : '');
}

function syncExportSize(preset) {
  const customInputs = document.getElementById('custom-inputs');
  if (preset === 'custom') {
    customInputs.style.display = 'flex';
  } else {
    customInputs.style.display = 'none';
    const [w, h] = preset.split('x').map(Number);
    state.exportWidth = w;
    state.exportHeight = h;
    document.getElementById('export-width').value = w;
    document.getElementById('export-height').value = h;
  }
  updateExportInfo();
  resizePreview();
  render();
}

function setStatus(msg) {
  document.getElementById('export-status').textContent = msg;
}

function doExport() {
  const btn = document.getElementById('export-btn');
  btn.disabled = true;
  const { w, h } = finalExportSize();
  const mp = w * h / 1e6;
  setStatus(mp > 30 ? `Generating ${mp.toFixed(0)} MP image — may take a minute…` : 'Generating…');

  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/export');
  xhr.setRequestHeader('Content-Type', 'application/json');
  xhr.responseType = 'json';

  xhr.onload = function () {
    btn.disabled = false;
    if (xhr.status === 200) {
      const b64 = xhr.response.data;
      const binary = atob(b64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      const blob = new Blob([bytes], { type: 'image/png' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'gradient.png';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatus('Downloaded.');
    } else {
      setStatus(`Error: server returned ${xhr.status}`);
    }
  };

  xhr.onerror = function () {
    btn.disabled = false;
    setStatus('Error: network error');
  };

  xhr.send(JSON.stringify({
    colors: state.colors,
    positions: state.positions,
    noise: state.noise,
    noiseDist: state.noiseDist,
    noiseSize: state.noiseSize,
    noiseMono: state.noiseMono,
    noiseBlend: state.noiseBlend,
    width: w,
    height: h,
    seed: state.seed,
  }));
}

// ── Init ───────────────────────────────────────────────────────────────────────

function init() {
  const fromUrl = loadFromQuery();
  if (!fromUrl) randomPositions();

  buildColorPickers();
  resizePreview();
  buildHandles();

  document.getElementById('seed').value = state.seed;
  document.getElementById('noise').value = state.noise;
  document.getElementById('noise-val').textContent = state.noise;
  document.getElementById('noise-size').value = state.noiseSize;
  document.getElementById('noise-size-val').textContent = state.noiseSize + 'px';
  document.getElementById('noise-dist').value = state.noiseDist;
  document.getElementById('noise-blend').value = state.noiseBlend;
  document.getElementById('noise-mono').checked = state.noiseMono;
  document.getElementById('export-width').value = state.exportWidth;
  document.getElementById('export-height').value = state.exportHeight;

  // Reflect loaded size in the preset dropdown
  const presetSel = document.getElementById('preset-size');
  const sizeKey = `${state.exportWidth}x${state.exportHeight}`;
  if ([...presetSel.options].some(o => o.value === sizeKey)) {
    presetSel.value = sizeKey;
  } else {
    presetSel.value = 'custom';
    document.getElementById('custom-inputs').style.display = 'flex';
  }
  document.getElementById('export-scale').value = String(state.exportScale);
  updateExportInfo();

  // Export scale
  document.getElementById('export-scale').addEventListener('change', e => {
    state.exportScale = Number(e.target.value) || 1;
    updateExportInfo();
  });

  // Point count
  document.getElementById('points-minus').addEventListener('click', () => {
    setPointCount(state.colors.length - 1);
  });
  document.getElementById('points-plus').addEventListener('click', () => {
    setPointCount(state.colors.length + 1);
  });

  // Randomize buttons
  document.getElementById('randomize-colors').addEventListener('click', () => {
    state.colors = state.colors.map(randomHex);
    buildColorPickers();
    state.colors.forEach((_, i) => updateHandle(i));
    scheduleRender();
  });

  document.getElementById('randomize-positions').addEventListener('click', () => {
    randomPositions();
    buildHandles();
    scheduleRender();
  });

  // Show/hide handles
  document.getElementById('show-handles').addEventListener('change', e => {
    state.showHandles = e.target.checked;
    document.getElementById('handles').style.display = state.showHandles ? '' : 'none';
  });

  // Noise slider
  const noiseSlider = document.getElementById('noise');
  const noiseVal = document.getElementById('noise-val');
  noiseSlider.addEventListener('input', e => {
    state.noise = Number(e.target.value);
    noiseVal.textContent = state.noise;
    scheduleRender();
  });

  // Grain size
  const sizeSlider = document.getElementById('noise-size');
  const sizeVal = document.getElementById('noise-size-val');
  sizeSlider.addEventListener('input', e => {
    state.noiseSize = Number(e.target.value);
    sizeVal.textContent = state.noiseSize + 'px';
    scheduleRender();
  });

  // Pattern / blend / monochrome
  document.getElementById('noise-dist').addEventListener('change', e => {
    state.noiseDist = e.target.value;
    scheduleRender();
  });
  document.getElementById('noise-blend').addEventListener('change', e => {
    state.noiseBlend = e.target.value;
    scheduleRender();
  });
  document.getElementById('noise-mono').addEventListener('change', e => {
    state.noiseMono = e.target.checked;
    scheduleRender();
  });

  // Seed
  document.getElementById('seed').addEventListener('change', e => {
    state.seed = Number(e.target.value) || 0;
  });
  document.getElementById('reroll-seed').addEventListener('click', () => {
    rerollSeed();
  });

  // Share
  document.getElementById('share-btn').addEventListener('click', copyShareLink);

  // Preset size
  presetSel.addEventListener('change', e => {
    syncExportSize(e.target.value);
  });

  // Custom W/H — preview follows
  document.getElementById('export-width').addEventListener('change', e => {
    state.exportWidth = Math.max(1, Number(e.target.value) || 2400);
    updateExportInfo();
    resizePreview();
    render();
  });
  document.getElementById('export-height').addEventListener('change', e => {
    state.exportHeight = Math.max(1, Number(e.target.value) || 2400);
    updateExportInfo();
    resizePreview();
    render();
  });

  // Export
  document.getElementById('export-btn').addEventListener('click', doExport);

  render();
}

document.addEventListener('DOMContentLoaded', init);
