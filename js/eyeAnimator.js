/**
 * Blinking-Only Living Eye Animator.
 * Keeps her eyes steadily looking forward in their natural photo pose and
 * triggers smooth, realistic eyelid blinks (with occasional double-blinks).
 */
export class EyeAnimator {
  constructor(eyeMeta) {
    this.blinkFrames = eyeMeta?.blinkFrames ?? [];

    this.blinkAmount = 0;
    this.blinkState = 'OPEN';
    this.blinkTimer = 1.4;
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;

    this.active = false;
  }

  reset() {
    this.blinkAmount = 0;
    this.blinkState = 'OPEN';
    this.blinkTimer = 1.2;
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;
    this.active = false;
  }

  activate() {
    this.active = true;
  }

  update(dt) {
    if (!this.active) return;

    if (this.blinkState === 'OPEN') {
      this.blinkTimer -= dt;
      if (this.blinkTimer <= 0) {
        this.blinkState = 'CLOSING';
        this.blinkProgress = 0;
      }
    } else if (this.blinkState === 'CLOSING') {
      this.blinkProgress += dt / 0.08;
      if (this.blinkProgress >= 1) {
        this.blinkProgress = 1;
        this.blinkAmount = 1;
        this.blinkState = 'OPENING';
      } else {
        const t = this.blinkProgress;
        this.blinkAmount = t * t * (3 - 2 * t);
      }
    } else if (this.blinkState === 'OPENING') {
      this.blinkProgress -= dt / 0.13;
      if (this.blinkProgress <= 0) {
        this.blinkProgress = 0;
        this.blinkAmount = 0;
        this.blinkState = 'OPEN';

        if (this.pendingDoubleBlink) {
          this.pendingDoubleBlink = false;
          this.blinkTimer = 0.15;
        } else {
          this.pendingDoubleBlink = Math.random() < 0.22;
          this.blinkTimer = 3.2 + Math.random() * 2.8;
        }
      } else {
        const t = this.blinkProgress;
        this.blinkAmount = t * t * (3 - 2 * t);
      }
    }
  }

  _findClosestBlinkFrame(blink) {
    if (!this.blinkFrames.length) return null;
    let best = this.blinkFrames[0];
    let bestDiff = Math.abs(best.blink - blink);
    for (let i = 1; i < this.blinkFrames.length; i++) {
      const diff = Math.abs(this.blinkFrames[i].blink - blink);
      if (diff < bestDiff) {
        best = this.blinkFrames[i];
        bestDiff = diff;
      }
    }
    return best;
  }

  renderLivingEyes(ctx, atlas, offsetX, offsetY, cellW, cellH, alpha) {
    if (alpha <= 0.05) return;

    const activeFrame = this._findClosestBlinkFrame(this.blinkAmount);
    if (!activeFrame || !activeFrame.eyes) return;

    for (const eyeCells of Object.values(activeFrame.eyes)) {
      for (let i = 0; i < eyeCells.length; i++) {
        const c = eyeCells[i];
        atlas.draw(
          ctx,
          c.ch,
          c.c,
          offsetX + c.x * cellW,
          offsetY + c.y * cellH,
          alpha
        );
      }
    }
  }
}
