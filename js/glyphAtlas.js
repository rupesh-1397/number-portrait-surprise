/**
 * Offscreen GPU-cached Glyph Texture Atlas.
 * Pre-renders every (glyphIndex, hexColor) pair used in the portrait onto a
 * single offscreen canvas so 60-120fps rendering uses hardware drawImage()
 * with zero fillText() baseline jitter.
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

  build(cells, irises = []) {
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

    // Register neutral scramble colors for the floating chaos phase
    const scrambleColors = ['#524844', '#7a6962', '#a88f84', '#d4b4a6'];
    for (let g = 0; g < this.glyphs.length; g++) {
      for (const sc of scrambleColors) {
        register(g, sc);
      }
    }

    // Register sclera & iris cell variants
    const eyeHelperColors = ['#cbb8b0', '#e6d8d2', '#f7efec', '#5c3c32', '#3a231c'];
    for (let g = 0; g < Math.min(this.glyphs.length, 16); g++) {
      for (const ec of eyeHelperColors) {
        register(g, ec);
      }
    }

    for (const iris of irises) {
      for (const cell of iris.cells) {
        register(cell.ch, cell.c);
      }
    }

    const total = uniquePairs.size;
    const cols = Math.max(1, Math.ceil(Math.sqrt(total)));
    const rows = Math.max(1, Math.ceil(total / cols));

    this.canvas.width = cols * this.tileW;
    this.canvas.height = rows * this.tileH;

    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    const fontSize = Math.max(6, Math.round(this.tileH * 0.92));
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
        this.glyphs[chIdx] || '#',
        sx + this.tileW * 0.5,
        sy + this.tileH * 0.53
      );

      this.map.set(key, { sx, sy });
      idx++;
    }

    this.scrambleColors = scrambleColors;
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
