/**
 * Real-Pixel Living Eye Animator.
 * Smoothly selects and cross-fades pre-rendered real-photo gaze & blink states
 * using critically damped springs—so her actual iris, catchlight, eyelashes,
 * and eyelid skin move naturally with zero synthetic stickers or overlays.
 */
export class EyeAnimator {
  constructor(eyeMeta) {
    this.gazeFrames = eyeMeta?.gazeFrames ?? [];
    this.blinkFrames = eyeMeta?.blinkFrames ?? [];

    this.gazeCurrent = 0;
    this.gazeVelocity = 0;
    this.gazeTarget = 0;
    this.gazeTimer = 1.4;
    this.gazeSequenceIdx = 0;
    this.gazePattern = [0.0, 0.72, 0.0, -0.68, 0.55, 0.0, -0.75, -0.25, 0.0];

    this.blinkAmount = 0;
    this.blinkState = 'OPEN';
    this.blinkTimer = 1.2;
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;

    this.active = false;
  }

  reset() {
    this.gazeCurrent = 0;
    this.gazeVelocity = 0;
    this.gazeTarget = 0;
    this.gazeTimer = 1.2;
    this.gazeSequenceIdx = 0;

    this.blinkAmount = 0;
    this.blinkState = 'OPEN';
    this.blinkTimer = 1.0;
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;
    this.active = false;
  }

  activate() {
    this.active = true;
  }

  update(dt) {
    if (!this.active) return;

    // 1. Autonomous Sideways Gaze (critically damped spring)
    this.gazeTimer -= dt;
    if (this.gazeTimer <= 0) {
      this.gazeSequenceIdx = (this.gazeSequenceIdx + 1) % this.gazePattern.length;
      const base = this.gazePattern[this.gazeSequenceIdx];
      const jitter = base === 0 ? 0 : (Math.random() - 0.5) * 0.12;
      this.gazeTarget = Math.max(-0.92, Math.min(0.92, base + jitter));
      this.gazeTimer = base === 0
        ? 1.9 + Math.random() * 1.6
        : 2.1 + Math.random() * 2.0;
    }

    const stiffness = 36.0;
    const damping = 12.0;
    const force = (this.gazeTarget - this.gazeCurrent) * stiffness;
    this.gazeVelocity = (this.gazeVelocity + force * dt) * Math.exp(-damping * dt);
    this.gazeCurrent += this.gazeVelocity * dt;

    // 2. Natural Asymmetric Blink Curve
    if (this.blinkState === 'OPEN') {
      this.blinkTimer -= dt;
      if (this.blinkTimer <= 0) {
        this.blinkState = 'CLOSING';
        this.blinkProgress = 0;
      }
    } else if (this.blinkState === 'CLOSING') {
      this.blinkProgress += dt / 0.085;
      if (this.blinkProgress >= 1) {
        this.blinkProgress = 1;
        this.blinkAmount = 1;
        this.blinkState = 'OPENING';
      } else {
        const t = this.blinkProgress;
        this.blinkAmount = t * t * (3 - 2 * t);
      }
    } else if (this.blinkState === 'OPENING') {
      this.blinkProgress -= dt / 0.135;
      if (this.blinkProgress <= 0) {
        this.blinkProgress = 0;
        this.blinkAmount = 0;
        this.blinkState = 'OPEN';

        if (this.pendingDoubleBlink) {
          this.pendingDoubleBlink = false;
          this.blinkTimer = 0.14;
        } else {
          this.pendingDoubleBlink = Math.random() < 0.24;
          this.blinkTimer = 3.0 + Math.random() * 3.0;
        }
      } else {
        const t = this.blinkProgress;
        this.blinkAmount = t * t * (3 - 2 * t);
      }
    }
  }

  _findClosestGazeFrame(gaze) {
    if (!this.gazeFrames.length) return null;
    let best = this.gazeFrames[0];
    let bestDiff = Math.abs(best.gaze - gaze);
    for (let i = 1; i < this.gazeFrames.length; i++) {
      const diff = Math.abs(this.gazeFrames[i].gaze - gaze);
      if (diff < bestDiff) {
        best = this.gazeFrames[i];
        bestDiff = diff;
      }
    }
    return best;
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

    // Blink takes priority when eyelid is closing/closed; otherwise render real gaze frame
    const activeFrame =
      this.blinkAmount > 0.08
        ? this._findClosestBlinkFrame(this.blinkAmount)
        : this._findClosestGazeFrame(this.gazeCurrent);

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
