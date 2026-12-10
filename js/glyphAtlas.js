/**
 * Offscreen GPU-cached Glyph Texture Atlas.
 * Pre-renders every (glyphIndex, hexColor) pair from the portrait, real-pixel
 * eye animation frames, and ambient dark-matrix backdrop onto an offscreen
 * sprite sheet for zero-jitter 60-120fps rendering.
 */
export class GlyphAtlas {
  constructor(glyphs, cellW, cellH, dpr) {
    this.glyphs = glyphs;
    this.cellW = cellW;
    this.cellH = cellH;
    this.dpr = dpr;

    this.tileW = Math.max(4, Math.ceil(cellW * dpr));
    this.tileH = Math.max(4, Math.ceil(cellH * dpr));

    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d');
    this.map = new Map();
  }

  build(cells, eyeMeta = {}) {
    const uniquePairs = new Map();

    const register = (chIdx, color) => {
      const key = `${chIdx}|${color}`;
      if (!uniquePairs.has(key)) {
        uniquePairs.set(key, { chIdx, color });
      }
    };

    for (let i = 0; i < cells.length; i++) {
      register(cells[i].ch, cells[i].c);
    }

    // Register all colors & glyphs used in real-pixel gaze & blink frames
    for (const frame of eyeMeta.gazeFrames || []) {
      for (const eyeCells of Object.values(frame.eyes || {})) {
        for (const c of eyeCells) register(c.ch, c.c);
      }
    }
    for (const frame of eyeMeta.blinkFrames || []) {
      for (const eyeCells of Object.values(frame.eyes || {})) {
        for (const c of eyeCells) register(c.ch, c.c);
      }
    }

    // Register ambient dark-matrix background glyphs & scramble tints
    this.bgPalette = ['#141418', '#1b1a20', '#24222b'];
    this.scrambleColors = ['#665a54', '#948178', '#c4aa9e', '#ebd1c5'];

    for (let g = 0; g < this.glyphs.length; g++) {
      for (const bc of this.bgPalette) register(g, bc);
      for (const sc of this.scrambleColors) register(g, sc);
    }

    const total = uniquePairs.size;
    const cols = Math.max(1, Math.ceil(Math.sqrt(total)));
    const rows = Math.max(1, Math.ceil(total / cols));

    this.canvas.width = cols * this.tileW;
    this.canvas.height = rows * this.tileH;

    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    const fontSize = Math.max(7, Math.round(this.tileH * 0.90));
    ctx.font = `700 ${fontSize}px "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    let idx = 0;
    for (const [key, { chIdx, color }] of uniquePairs.entries()) {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const sx = col * this.tileW;
      const sy = row * this.tileH;

      ctx.fillStyle = color;
      ctx.fillText(
        this.glyphs[chIdx] || '0',
        sx + this.tileW * 0.5,
        sy + this.tileH * 0.53
      );

      this.map.set(key, { sx, sy });
      idx++;
    }
  }

  draw(ctx, chIdx, color, destX, destY, alpha = 1) {
    const entry = this.map.get(`${chIdx}|${color}`);
    if (!entry) return;

    if (alpha < 0.999) {
      ctx.globalAlpha = alpha;
      ctx.drawImage(
        this.canvas,
        entry.sx,
        entry.sy,
        this.tileW,
        this.tileH,
        destX,
        destY,
        this.cellW,
        this.cellH
      );
      ctx.globalAlpha = 1;
    } else {
      ctx.drawImage(
        this.canvas,
        entry.sx,
        entry.sy,
        this.tileW,
        this.tileH,
        destX,
        destY,
        this.cellW,
        this.cellH
      );
    }
  }
}
