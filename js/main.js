import { GlyphAtlas } from './glyphAtlas.js';
import { ParticleEngine } from './particleEngine.js';
import { EyeAnimator } from './eyeAnimator.js';

const canvas = document.getElementById('portrait-canvas');
const ctx = canvas.getContext('2d', { alpha: false });
const introText = document.getElementById('intro-text');
const replayBtn = document.getElementById('replay-btn');
const statusMsg = document.getElementById('status-message');

let portraitData = null;
let atlas = null;
let engine = null;
let eyeAnimator = null;

let dpr = 1;
let viewW = 0;
let viewH = 0;
let offsetX = 0;
let offsetY = 0;
let cellW = 8;
let cellH = 8;

let bgMatrixCells = [];
let bgFade = 0;
let timelineTimers = [];
let lastTimestamp = 0;

function clearTimers() {
  for (const id of timelineTimers) clearTimeout(id);
  timelineTimers = [];
}

function schedule(fn, ms) {
  const id = setTimeout(fn, ms);
  timelineTimers.push(id);
}

/**
 * Generates an elegant, full-screen dark-matrix backdrop (matching the subtle
 * dim character grid around the portrait in the reference screenshot) with a
 * soft radial spotlight behind the subject.
 */
function buildAmbientMatrix() {
  bgMatrixCells = [];
  if (!portraitData || !atlas) return;

  const glyphCount = portraitData.glyphs.length;
  const cols = Math.ceil(viewW / cellW) + 1;
  const rows = Math.ceil(viewH / cellH) + 1;

  // Center the grid alignment seamlessly with the portrait grid
  const startX = offsetX - Math.ceil(offsetX / cellW) * cellW;
  const startY = offsetY - Math.ceil(offsetY / cellH) * cellH;

  const centerX = viewW * 0.5;
  const centerY = viewH * 0.48;
  const maxRadius = Math.hypot(viewW * 0.55, viewH * 0.55);

  const sparseGlyphs = [0, 1, 2, 3, 4, 8, 9, 10, 11];

  for (let r = 0; r < rows; r++) {
    const py = startY + r * cellH;
    for (let c = 0; c < cols; c++) {
      const px = startX + c * cellW;
      const dist = Math.hypot(px - centerX, py - centerY);
      const norm = Math.min(1, dist / maxRadius);

      // Soft radial spotlight: slightly brighter behind her, deeper near edges
      const paletteIdx = norm < 0.48 ? 2 : norm < 0.78 ? 1 : 0;
      const chIdx =
        sparseGlyphs[(r * 31 + c * 17) % sparseGlyphs.length] % glyphCount;

      bgMatrixCells.push({
        x: px,
        y: py,
        ch: chIdx,
        color: atlas.bgPalette[paletteIdx],
      });
    }
  }
}

function computeLayout() {
  if (!portraitData) return;

  dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  viewW = window.innerWidth;
  viewH = window.innerHeight;

  canvas.width = Math.round(viewW * dpr);
  canvas.height = Math.round(viewH * dpr);
  canvas.style.width = `${viewW}px`;
  canvas.style.height = `${viewH}px`;

  const cols = portraitData.cols;
  const rows = portraitData.rows;
  const aspectRatio = portraitData.cellAspect || 1.06;

  const maxW = viewW * 0.92;
  const maxH = viewH * 0.90;

  const rawCellW = Math.min(maxW / cols, maxH / (rows * aspectRatio));
  cellW = Math.max(4, rawCellW);
  cellH = cellW * aspectRatio;

  const totalW = cols * cellW;
  const totalH = rows * cellH;

  offsetX = (viewW - totalW) * 0.5;
  offsetY = (viewH - totalH) * 0.5;

  atlas = new GlyphAtlas(portraitData.glyphs, cellW, cellH, dpr);
  atlas.build(portraitData.cells, portraitData.eyeMeta || {});
  buildAmbientMatrix();

  if (engine) {
    engine.updateLayout(offsetX, offsetY, cellW, cellH, viewW, viewH);
  }
}

function startExperience() {
  clearTimers();
  replayBtn.classList.remove('visible');
  bgFade = 0;

  introText.classList.remove('visible', 'dissolve');
  void introText.offsetWidth;

  engine.resetToScatter(viewW, viewH);
  engine.phase = 'IDLE';
  eyeAnimator.reset();

  // 1. Fade in "A surprise for you"
  schedule(() => {
    introText.classList.add('visible');
  }, 150);

  // 2. Dissolve text & illuminate ambient matrix + scattered characters
  schedule(() => {
    introText.classList.add('dissolve');
    engine.resetToScatter(viewW, viewH);
  }, 2150);

  // 3. Smoothly pull scattered characters into her portrait
  schedule(() => {
    engine.beginAssembly();
  }, 3600);

  // 4. Activate real-pixel eye blinking & sideways gaze
  schedule(() => {
    eyeAnimator.activate();
  }, 5500);

  // 5. Reveal subtle Replay button
  schedule(() => {
    replayBtn.classList.add('visible');
  }, 7000);
}

function renderFrame(timestamp) {
  if (!lastTimestamp) lastTimestamp = timestamp;
  const dt = Math.min(0.033, Math.max(0.001, (timestamp - lastTimestamp) / 1000));
  lastTimestamp = timestamp;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#070709';
  ctx.fillRect(0, 0, viewW, viewH);

  // Soft radial studio glow behind the portrait
  if (bgFade > 0.01) {
    const grad = ctx.createRadialGradient(
      viewW * 0.5,
      viewH * 0.48,
      Math.min(viewW, viewH) * 0.05,
      viewW * 0.5,
      viewH * 0.5,
      Math.max(viewW, viewH) * 0.65
    );
    grad.addColorStop(0, `rgba(38, 28, 26, ${0.42 * bgFade})`);
    grad.addColorStop(0.55, `rgba(14, 13, 16, ${0.25 * bgFade})`);
    grad.addColorStop(1, 'rgba(5, 5, 7, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, viewW, viewH);
  }

  if (engine && atlas && engine.phase !== 'IDLE') {
    bgFade = Math.min(1, bgFade + dt * 0.9);

    // Draw elegant full-screen dark character matrix backdrop
    for (let i = 0; i < bgMatrixCells.length; i++) {
      const bc = bgMatrixCells[i];
      atlas.draw(ctx, bc.ch, bc.color, bc.x, bc.y, bgFade);
    }

    const settleRatio = engine.update(dt);
    eyeAnimator.update(dt);

    const scramblePalette = atlas.scrambleColors;

    // Draw full portrait cutout characters
    for (let i = 0; i < engine.count; i++) {
      if (engine.eyeRegion[i] !== 0 && engine.progress[i] > 0.88) {
        continue;
      }

      const a = engine.alpha[i];
      if (a <= 0.01) continue;

      const color =
        engine.progress[i] < 0.45
          ? scramblePalette[engine.scrambleTint[i]]
          : engine.colors[i];

      atlas.draw(ctx, engine.currentGlyph[i], color, engine.x[i], engine.y[i], a);
    }

    // Draw real-pixel living eyes once face settles
    const eyeBlend = Math.max(0, (settleRatio - 0.60) / 0.40);
    if (eyeBlend > 0) {
      eyeAnimator.renderLivingEyes(
        ctx,
        atlas,
        offsetX,
        offsetY,
        cellW,
        cellH,
        eyeBlend
      );
    }
  }

  requestAnimationFrame(renderFrame);
}

async function init() {
  try {
    const response = await fetch('data/portrait_data.json?v=4');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    portraitData = await response.json();

    engine = new ParticleEngine(portraitData.cells, portraitData.glyphs.length);
    eyeAnimator = new EyeAnimator(portraitData.eyeMeta);

    computeLayout();

    let resizeTimeout;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimeout);
      resizeTimeout = setTimeout(computeLayout, 120);
    });

    replayBtn.addEventListener('click', startExperience);

    lastTimestamp = 0;
    requestAnimationFrame(renderFrame);
    startExperience();
  } catch (err) {
    console.error('Portrait data failed to load:', err);
    statusMsg.textContent =
      'Run python_pipeline/generate_portrait.py first to generate data/portrait_data.json.';
    statusMsg.classList.remove('hidden');
  }
}

init();
