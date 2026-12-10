/**
 * Particle Physics & Convergence Engine.
 * Smoothly transitions thousands of scattered alphanumeric glyphs into exact
 * sub-pixel portrait coordinates using quintic ease-out + critically damped
 * trajectory locking so settled characters never jitter.
 */
function quinticOut(t) {
  const inv = 1 - t;
  return 1 - inv * inv * inv * inv * inv;
}

export class ParticleEngine {
  constructor(cells, glyphCount) {
    this.glyphCount = glyphCount;
    this.count = cells.length;

    // Structure-of-Arrays (SoA) for cache-friendly 60-120fps iteration
    this.gx = new Float32Array(this.count);
    this.gy = new Float32Array(this.count);
    this.targetX = new Float32Array(this.count);
    this.targetY = new Float32Array(this.count);

    this.startX = new Float32Array(this.count);
    this.startY = new Float32Array(this.count);
    this.ctrlX = new Float32Array(this.count);
    this.ctrlY = new Float32Array(this.count);

    this.x = new Float32Array(this.count);
    this.y = new Float32Array(this.count);

    this.driftAngle = new Float32Array(this.count);
    this.driftSpeed = new Float32Array(this.count);
    this.driftRadius = new Float32Array(this.count);

    this.delay = new Float32Array(this.count);
    this.duration = new Float32Array(this.count);
    this.progress = new Float32Array(this.count);
    this.alpha = new Float32Array(this.count);

    this.targetGlyph = new Uint8Array(this.count);
    this.currentGlyph = new Uint8Array(this.count);
    this.scrambleTint = new Uint8Array(this.count);
    this.colors = new Array(this.count);

    this.eyeRegion = new Uint8Array(this.count);
    this.eyeU = new Float32Array(this.count);
    this.eyeV = new Float32Array(this.count);
    this.brightness = new Float32Array(this.count);

    this.centerGridX = 50;
    this.centerGridY = 50;
    this.phase = 'IDLE'; // IDLE | SCATTER | ASSEMBLE | LIVING
    this.phaseTime = 0;

    this._initCells(cells);
  }

  _initCells(cells) {
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;

    for (let i = 0; i < this.count; i++) {
      const c = cells[i];
      this.gx[i] = c.x;
      this.gy[i] = c.y;
      this.targetGlyph[i] = c.ch;
      this.colors[i] = c.c;
      this.brightness[i] = c.b ?? 0.5;
      this.eyeRegion[i] = c.eye ?? 0;
      this.eyeU[i] = c.u ?? 0;
      this.eyeV[i] = c.v ?? 0;

      if (c.x < minX) minX = c.x;
      if (c.x > maxX) maxX = c.x;
      if (c.y < minY) minY = c.y;
      if (c.y > maxY) maxY = c.y;
    }

    this.centerGridX = (minX + maxX) * 0.5;
    this.centerGridY = (minY + maxY) * 0.42;
  }

  updateLayout(offsetX, offsetY, cellW, cellH, viewW, viewH) {
    this.viewW = viewW;
    this.viewH = viewH;

    for (let i = 0; i < this.count; i++) {
      this.targetX[i] = offsetX + this.gx[i] * cellW;
      this.targetY[i] = offsetY + this.gy[i] * cellH;

      if (this.phase === 'LIVING') {
        this.x[i] = this.targetX[i];
        this.y[i] = this.targetY[i];
      }
    }
  }

  resetToScatter(viewW, viewH) {
    this.viewW = viewW;
    this.viewH = viewH;
    this.phase = 'SCATTER';
    this.phaseTime = 0;

    const maxDist = Math.hypot(65, 75);

    for (let i = 0; i < this.count; i++) {
      // Distribute across full viewport with soft margin
      const rx = Math.random() * viewW;
      const ry = Math.random() * viewH;

      this.startX[i] = rx;
      this.startY[i] = ry;
      this.x[i] = rx;
      this.y[i] = ry;

      this.driftAngle[i] = Math.random() * Math.PI * 2;
      this.driftSpeed[i] = 0.6 + Math.random() * 1.1;
      this.driftRadius[i] = 14 + Math.random() * 28;

      // Radial stagger: face center locks in first, hair/shoulders sweep in smoothly
      const dist = Math.hypot(
        this.gx[i] - this.centerGridX,
        this.gy[i] - this.centerGridY
      );
      const normDist = Math.min(1, dist / maxDist);

      this.delay[i] = normDist * 0.85 + Math.random() * 0.25;
      this.duration[i] = 2.1 + Math.random() * 0.65;
      this.progress[i] = 0;
      this.alpha[i] = 0;

      this.currentGlyph[i] = Math.floor(Math.random() * this.glyphCount);
      this.scrambleTint[i] = Math.floor(Math.random() * 4);
    }
  }

  beginAssembly() {
    this.phase = 'ASSEMBLE';
    this.phaseTime = 0;

    for (let i = 0; i < this.count; i++) {
      // Snapshot exact floating position at the moment assembly starts (no jump!)
      this.startX[i] = this.x[i];
      this.startY[i] = this.y[i];

      // Gentle curved arc control point for organic swirl into place
      const midX = (this.startX[i] + this.targetX[i]) * 0.5;
      const midY = (this.startY[i] + this.targetY[i]) * 0.5;
      const dx = this.targetX[i] - this.startX[i];
      const dy = this.targetY[i] - this.startY[i];
      const arc = (Math.random() - 0.5) * 0.28;

      this.ctrlX[i] = midX - dy * arc;
      this.ctrlY[i] = midY + dx * arc;
    }
  }

  update(dt) {
    if (this.phase === 'IDLE' || this.phase === 'LIVING') return 1;

    this.phaseTime += dt;

    if (this.phase === 'SCATTER') {
      const fadeIn = Math.min(1, this.phaseTime / 0.85);
      for (let i = 0; i < this.count; i++) {
        const a = this.driftAngle[i] + this.phaseTime * this.driftSpeed[i];
        this.x[i] = this.startX[i] + Math.cos(a) * this.driftRadius[i];
        this.y[i] = this.startY[i] + Math.sin(a * 0.85) * this.driftRadius[i];
        this.alpha[i] = fadeIn * (0.45 + 0.55 * this.brightness[i]);

        if (Math.random() < 0.08) {
          this.currentGlyph[i] = (this.currentGlyph[i] + 1) % this.glyphCount;
        }
      }
      return 0;
    }

    if (this.phase === 'ASSEMBLE') {
      let settledCount = 0;

      for (let i = 0; i < this.count; i++) {
        const localT = (this.phaseTime - this.delay[i]) / this.duration[i];

        if (localT <= 0) {
          // Still drifting gently before its wave arrives
          const a = this.driftAngle[i] + (this.phaseTime + 1.5) * this.driftSpeed[i];
          this.x[i] = this.startX[i] + Math.cos(a) * 8;
          this.y[i] = this.startY[i] + Math.sin(a) * 8;
          this.alpha[i] = 0.65;
          if (Math.random() < 0.1) {
            this.currentGlyph[i] = (this.currentGlyph[i] + 3) % this.glyphCount;
          }
          continue;
        }

        if (localT >= 1) {
          this.x[i] = this.targetX[i];
          this.y[i] = this.targetY[i];
          this.alpha[i] = 1;
          this.progress[i] = 1;
          this.currentGlyph[i] = this.targetGlyph[i];
          settledCount++;
          continue;
        }

        const e = quinticOut(localT);
        const inv = 1 - e;

        // Quadratic Bezier interpolation -> ultra-smooth curved convergence
        this.x[i] =
          inv * inv * this.startX[i] +
          2 * inv * e * this.ctrlX[i] +
          e * e * this.targetX[i];
        this.y[i] =
          inv * inv * this.startY[i] +
          2 * inv * e * this.ctrlY[i] +
          e * e * this.targetY[i];

        this.alpha[i] = Math.min(1, 0.55 + e * 0.45);
        this.progress[i] = e;

        // Lock glyph once 78% settled so there is zero shimmer near rest
        if (e > 0.78) {
          this.currentGlyph[i] = this.targetGlyph[i];
        } else if (Math.random() < 0.14 * (1 - e)) {
          this.currentGlyph[i] = Math.floor(Math.random() * this.glyphCount);
        }
      }

      const ratio = settledCount / this.count;
      if (settledCount === this.count) {
        this.phase = 'LIVING';
      }
      return ratio;
    }

    return 1;
  }
}
