/**
 * Autonomous Living Eye State Machine.
 * Controls natural sideways eye glances along the head's exact tilt angle
 * and organic asymmetric blinking (including occasional double-blinks)
 * using critically damped spring physics for silky, zero-jitter motion.
 */
export class EyeAnimator {
  constructor(eyeMeta) {
    this.tiltAngle = eyeMeta?.tiltAngle ?? 0;
    this.cosT = Math.cos(this.tiltAngle);
    this.sinT = Math.sin(this.tiltAngle);

    this.irises = eyeMeta?.irises ?? [];

    // Gaze spring state (normalized [-1, 1] along eye axis)
    this.gazeCurrent = 0;
    this.gazeVelocity = 0;
    this.gazeTarget = 0;
    this.gazeTimer = 1.4;
    this.gazeSequenceIdx = 0;

    // Natural non-repetitive glance targets
    this.gazePattern = [0.0, 0.68, 0.0, -0.62, 0.52, 0.0, -0.7, -0.25, 0.0];

    // Blink state machine
    this.blinkAmount = 0; // 0 = open, 1 = closed
    this.blinkState = 'OPEN'; // OPEN | CLOSING | OPENING
    this.blinkTimer = 1.1; // First soft blink shortly after portrait forms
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
    this.blinkTimer = 0.9;
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;
    this.active = false;
  }

  activate() {
    this.active = true;
  }

  update(dt) {
    if (!this.active) return;

    // 1. Update Autonomous Sideways Gaze (critically damped spring)
    this.gazeTimer -= dt;
    if (this.gazeTimer <= 0) {
      this.gazeSequenceIdx = (this.gazeSequenceIdx + 1) % this.gazePattern.length;
      const base = this.gazePattern[this.gazeSequenceIdx];
      const jitter = base === 0 ? 0 : (Math.random() - 0.5) * 0.14;
      this.gazeTarget = Math.max(-0.85, Math.min(0.85, base + jitter));
      this.gazeTimer = base === 0
        ? 1.9 + Math.random() * 1.8
        : 2.1 + Math.random() * 2.1;
    }

    const stiffness = 34.0;
    const damping = 11.8; // Slightly overdamped -> zero overshoot, velvet glide
    const force = (this.gazeTarget - this.gazeCurrent) * stiffness;
    this.gazeVelocity = (this.gazeVelocity + force * dt) * Math.exp(-damping * dt);
    this.gazeCurrent += this.gazeVelocity * dt;

    // 2. Update Autonomous Blink Envelope
    if (this.blinkState === 'OPEN') {
      this.blinkTimer -= dt;
      if (this.blinkTimer <= 0) {
        this.blinkState = 'CLOSING';
        this.blinkProgress = 0;
      }
    } else if (this.blinkState === 'CLOSING') {
      // Fast, natural eyelid closure (~85ms)
      this.blinkProgress += dt / 0.085;
      if (this.blinkProgress >= 1) {
        this.blinkProgress = 1;
        this.blinkAmount = 1;
        this.blinkState = 'OPENING';
      } else {
        // Smooth ease-in-out
        const t = this.blinkProgress;
        this.blinkAmount = t * t * (3 - 2 * t);
      }
    } else if (this.blinkState === 'OPENING') {
      // Slightly gentler eyelid opening (~135ms)
      this.blinkProgress -= dt / 0.135;
      if (this.blinkProgress <= 0) {
        this.blinkProgress = 0;
        this.blinkAmount = 0;
        this.blinkState = 'OPEN';

        if (this.pendingDoubleBlink) {
          this.pendingDoubleBlink = false;
          this.blinkTimer = 0.14; // Quick natural follow-up blink
        } else {
          this.pendingDoubleBlink = Math.random() < 0.22;
          this.blinkTimer = 3.1 + Math.random() * 3.1;
        }
      } else {
        const t = this.blinkProgress;
        this.blinkAmount = t * t * (3 - 2 * t);
      }
    }
  }

  /**
   * Renders the living eyes (sclera background, smoothly gliding iris cluster,
   * and upper-eyelid blink sweep) cleanly clipped inside each eye opening.
   */
  renderLivingEyes(ctx, atlas, engine, offsetX, offsetY, cellW, cellH, globalAlpha) {
    if (globalAlpha <= 0.05) return;

    const blink = this.blinkAmount;
    const gaze = this.gazeCurrent;

    // 1. Render base eye socket cells (sclera + dynamic eyelid closure)
    for (let i = 0; i < engine.count; i++) {
      const eyeId = engine.eyeRegion[i];
      if (eyeId === 0) continue;

      const px = engine.x[i];
      const py = engine.y[i];
      const a = engine.alpha[i] * globalAlpha;

      // Normalized vertical coordinate v in [-1 (top lid), +1 (bottom lid)]
      const v = engine.eyeV[i];
      // Upper lid sweeps from v = -1.05 down to v = +1.05 as blink goes 0 -> 1
      const lidThreshold = -1.08 + blink * 2.16;

      if (v < lidThreshold) {
        // Covered by descending upper eyelid -> warm skin shadow glyphs
        const creaseDist = lidThreshold - v;
        const lidColor = creaseDist < 0.28 ? '#3a231c' : '#5c3c32';
        const lidGlyph = creaseDist < 0.28 ? 2 : 5;
        atlas.draw(ctx, lidGlyph, lidColor, px, py, a);
      } else {
        // Open portion of eye socket -> clean sclera behind movable iris
        const scleraColor = Math.abs(v) > 0.65 ? '#cbb8b0' : '#e6d8d2';
        const scleraGlyph = Math.abs(v) > 0.65 ? 3 : 6;
        atlas.draw(ctx, scleraGlyph, scleraColor, px, py, a);
      }
    }

    // 2. Render smoothly gliding Iris + Catchlight clusters along tilted eye axis
    if (blink < 0.94) {
      for (const iris of this.irises) {
        const travelPx = gaze * iris.maxTravel * cellW;
        const shiftX = travelPx * this.cosT;
        const shiftY = travelPx * this.sinT;

        for (const ic of iris.cells) {
          // Local position inside eye socket after sideways glance shift
          const shiftedGridX = ic.x + (travelPx * this.cosT) / cellW;
          const shiftedGridY = ic.y + (travelPx * this.sinT) / cellH;

          // Compute normalized (u, v) inside eye opening to clip cleanly at eyelids
          const dx = shiftedGridX - iris.socketCenterX;
          const dy = shiftedGridY - iris.socketCenterY;
          const u = (dx * this.cosT + dy * this.sinT) / iris.socketRx;
          const v = (-dx * this.sinT + dy * this.cosT) / iris.socketRy;

          // Almond eye boundary check: u^2 + v^2 <= 1.02
          if (u * u + v * v > 1.04) continue;

          // Upper eyelid occlusion check
          const lidThreshold = -1.08 + blink * 2.16;
          if (v < lidThreshold) continue;

          const destX = offsetX + ic.x * cellW + shiftX;
          const destY = offsetY + ic.y * cellH + shiftY;
          atlas.draw(ctx, ic.ch, ic.c, destX, destY, globalAlpha);
        }
      }
    }
  }
}
