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

let timelineTimers = [];
let lastTimestamp = 0;
let rafId = null;

function clearTimers() {
  for (const id of timelineTimers) clearTimeout(id);
  timelineTimers = [];
}

function schedule(fn, ms) {
  const id = setTimeout(fn, ms);
  timelineTimers.push(id);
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
  const aspectRatio = portraitData.cellAspect || 1.0;

  // Fit portrait cleanly with comfortable breathing room on mobile & desktop
  const maxW = viewW * 0.90;
  const maxH = viewH * 0.88;

  const rawCellW = Math.min(maxW / cols, maxH / (rows * aspectRatio));
  cellW = Math.max(3, rawCellW);
  cellH = cellW * aspectRatio;

  const totalW = cols * cellW;
  const totalH = rows * cellH;

  offsetX = (viewW - totalW) * 0.5;
  offsetY = (viewH - totalH) * 0.5;

  atlas = new GlyphAtlas(portraitData.glyphs, cellW, cellH, dpr);
  atlas.build(portraitData.cells, portraitData.eyeMeta?.irises || []);

  if (engine) {
    engine.updateLayout(offsetX, offsetY, cellW, cellH, viewW, viewH);
  }
}

function startExperience() {
  clearTimers();
  replayBtn.classList.remove('visible');

  // Reset intro text cleanly
  introText.classList.remove('visible', 'dissolve');
  void introText.offsetWidth; // Force reflow

  engine.resetToScatter(viewW, viewH);
  engine.phase = 'IDLE';
  eyeAnimator.reset();

  // Step 1: Fade in "A surprise for you"
  schedule(() => {
    introText.classList.add('visible');
  }, 150);

  // Step 2: Dissolve opening text & ignite scattered numbers, letters, symbols
  schedule(() => {
    introText.classList.add('dissolve');
    engine.resetToScatter(viewW, viewH);
  }, 2150);

  // Step 3: Pull scattered characters smoothly into the portrait
  schedule(() => {
    engine.beginAssembly();
  }, 3650);

  // Step 4: Activate living eye blinking & gaze as face finishes forming
  schedule(() => {
    eyeAnimator.activate();
  }, 5650);

  // Step 5: Reveal subtle replay button once settled
  schedule(() => {
    replayBtn.classList.add('visible');
  }, 7100);
}

function renderFrame(timestamp) {
  if (!lastTimestamp) lastTimestamp = timestamp;
  // Clamp dt to 33ms max so background tab switches never cause physics jumps
  const dt = Math.min(0.033, Math.max(0.001, (timestamp - lastTimestamp) / 1000));
  lastTimestamp = timestamp;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, viewW, viewH);

  if (engine && atlas && engine.phase !== 'IDLE') {
    const settleRatio = engine.update(dt);
    eyeAnimator.update(dt);

    const scramblePalette = atlas.scrambleColors;

    // Draw all non-eye body, hair, and face glyphs
    for (let i = 0; i < engine.count; i++) {
      // Once portrait nears assembly, eye socket cells are handled by EyeAnimator
      if (engine.eyeRegion[i] !== 0 && engine.progress[i] > 0.85) {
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

    // Draw living eyes with smooth sub-pixel gaze & eyelid blink
    const eyeBlend = Math.max(0, (settleRatio - 0.55) / 0.45);
    if (eyeBlend > 0) {
      eyeAnimator.renderLivingEyes(
        ctx,
        atlas,
        engine,
        offsetX,
        offsetY,
        cellW,
        cellH,
        eyeBlend
      );
    }
  }

  rafId = requestAnimationFrame(renderFrame);
}

async function init() {
  try {
    const response = await fetch('data/portrait_data.json');
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    portraitData = await response.json();

    engine = new ParticleEngine(portraitData.cells, portraitData.glyphs.length);
    eyeAnimator = new EyeAnimator(portraitData.eyeMeta);

    computeLayout();

    let resizeTimeout;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimeout);
      resizeTimeout = setTimeout(() => {
        computeLayout();
      }, 120);
    });

    replayBtn.addEventListener('click', () => {
      startExperience();
    });

    lastTimestamp = 0;
    rafId = requestAnimationFrame(renderFrame);
    startExperience();
  } catch (err) {
    console.error('Portrait data failed to load:', err);
    statusMsg.textContent =
      'Run python_pipeline/generate_portrait.py first to generate data/portrait_data.json.';
    statusMsg.classList.remove('hidden');
  }
}

init();
