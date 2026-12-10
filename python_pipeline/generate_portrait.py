"""
Living Character Portrait Pipeline (Pre-Cutout + Sharp Glyph Edition)
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

GLYPH_RAMP = ".:;-~=+*1234567890abcdefhkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ@#$%&"
GRID_COLS = 78
CELL_ASPECT = 1.06


def quantize_hex(rgb: np.ndarray) -> str:
    r = int(np.clip((int(rgb[0]) // 8) * 8, 0, 255))
    g = int(np.clip((int(rgb[1]) // 8) * 8, 0, 255))
    b = int(np.clip((int(rgb[2]) // 8) * 8, 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def load_precutout_image(image_path: Path) -> np.ndarray:
    print("[1/4] Loading your cutout image directly...")
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Could not read image file: {image_path}")

    if raw.ndim == 3 and raw.shape[2] == 4:
        rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
        alpha = raw[:, :, 3]
        if int(np.min(alpha)) < 240:
            return np.dstack([rgb, alpha])
    else:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

    h, w, _ = rgb.shape
    near_black = (
        (rgb[:, :, 0] <= 12)
        & (rgb[:, :, 1] <= 12)
        & (rgb[:, :, 2] <= 12)
    ).astype(np.uint8)

    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    bg_flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY

    for sx, sy in [(0, 0), (w - 1, 0), (0, int(h * 0.25)), (w - 1, int(h * 0.25))]:
        if near_black[sy, sx] == 1 and ff_mask[sy + 1, sx + 1] == 0:
            cv2.floodFill(near_black.copy(), ff_mask, (sx, sy), 255, flags=bg_flags)

    exterior_bg = ff_mask[1:-1, 1:-1] > 0
    alpha = np.where(exterior_bg, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    return np.dstack([rgb, alpha])


def detect_eye_landmarks(rgb: np.ndarray, alpha: np.ndarray, debug_dir: Path):
    print("[2/4] Detecting both iris centers & head tilt angle...")
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    est_r = max(5, int(round(w * 0.032)))
    flank_dx = max(8, int(round(est_r * 1.75)))

    # Tightened vertical band strictly below eyebrows (0.21h -> 0.36h)
    y_min = max(est_r + 2, int(h * 0.21))
    y_max = min(h - est_r - 2, int(h * 0.36))
    x_min = max(flank_dx + 2, int(w * 0.28))
    x_max = min(w - flank_dx - 2, int(w * 0.72))

    center_patch = blur[y_min:y_max, x_min:x_max]
    left_flank = blur[y_min:y_max, x_min - flank_dx : x_max - flank_dx]
    right_flank = blur[y_min:y_max, x_min + flank_dx : x_max + flank_dx]

    fg_mask = (alpha[y_min:y_max, x_min:x_max] > 200).astype(np.float32)
    darkness_weight = np.clip((145.0 - center_patch) / 145.0, 0.0, 1.0) ** 2.0
    flank_contrast = np.maximum(0.0, 0.5 * (left_flank + right_flank) - center_patch)
    score_map = flank_contrast * darkness_weight * fg_mask

    mid_col = (x_max - x_min) // 2

    def find_eye(col_start: int, col_end: int, fb_x: float, fb_y: float):
        sub = score_map[:, col_start:col_end]
        if sub.size == 0 or float(np.max(sub)) <= 0.0:
            cx, cy = w * fb_x, h * fb_y
        else:
            py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
            coarse_x = x_min + col_start + px
            coarse_y = y_min + py

            win_x = max(6, int(round(est_r * 1.3)))
            win_y = max(5, int(round(est_r * 1.0)))
            ix0 = max(0, coarse_x - win_x)
            ix1 = min(w, coarse_x + win_x + 1)
            iy0 = max(0, coarse_y - win_y)
            iy1 = min(h, coarse_y + win_y + 1)

            patch = gray[iy0:iy1, ix0:ix1]
            w_map = np.power(np.maximum(0.0, 255.0 - patch), 3.4)
            total_w = float(np.sum(w_map))
            if total_w > 0:
                yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
                cx = float(np.sum(xx * w_map) / total_w)
                cy = float(np.sum(yy * w_map) / total_w)
            else:
                cx, cy = float(coarse_x), float(coarse_y)

        return {"cx": cx, "cy": cy}

    left_eye = find_eye(0, mid_col, 0.375, 0.305)
    right_eye = find_eye(mid_col, x_max - x_min, 0.615, 0.245)

    ipd = math.hypot(right_eye["cx"] - left_eye["cx"], right_eye["cy"] - left_eye["cy"])
    if ipd < w * 0.16 or ipd > w * 0.36:
        left_eye = {"cx": w * 0.375, "cy": h * 0.305}
        right_eye = {"cx": w * 0.615, "cy": h * 0.245}
        ipd = math.hypot(right_eye["cx"] - left_eye["cx"], right_eye["cy"] - left_eye["cy"])

    socket_rx = ipd * 0.26
    socket_ry = socket_rx * 0.52
    for e in (left_eye, right_eye):
        e["rx"] = socket_rx
        e["ry"] = socket_ry

    tilt_angle = float(
        math.atan2(right_eye["cy"] - left_eye["cy"], right_eye["cx"] - left_eye["cx"])
    )

    dbg = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    deg = math.degrees(tilt_angle)
    for e in (left_eye, right_eye):
        cv2.ellipse(
            dbg,
            (int(round(e["cx"])), int(round(e["cy"]))),
            (int(round(e["rx"])), int(round(e["ry"]))),
            deg,
            0,
            360,
            (0, 255, 80),
            2,
        )
    cv2.imwrite(str(debug_dir / "eye_debug_preview.png"), dbg)

    return {
        "tilt_angle": tilt_angle,
        "eyes": [
            {"id": 1, **left_eye},
            {"id": 2, **right_eye},
        ],
    }


def enhance_portrait_grade(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    float_rgb = enhanced.astype(np.float32) / 255.0
    float_rgb = np.power(np.clip(float_rgb, 0.0, 1.0), 0.74)

    hsv = cv2.cvtColor((float_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.18, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.10 + 12.0, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def synthesize_real_eye_state(
    rgb_graded: np.ndarray,
    eye: dict,
    tilt: float,
    gaze: float,
    blink: float,
) -> np.ndarray:
    h, w, _ = rgb_graded.shape
    cx, cy = eye["cx"], eye["cy"]
    rx, ry = eye["rx"], eye["ry"]
    cos_t = math.cos(tilt)
    sin_t = math.sin(tilt)

    pad = int(math.ceil(rx * 1.6))
    x0 = max(0, int(math.floor(cx - pad)))
    x1 = min(w, int(math.ceil(cx + pad)))
    y0 = max(0, int(math.floor(cy - pad)))
    y1 = min(h, int(math.ceil(cy + pad)))

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy

    u = (dx * cos_t + dy * sin_t) / rx
    v = (-dx * sin_t + dy * cos_t) / ry

    r2 = u * u + v * v
    socket_mask = np.clip((1.12 - r2) / 0.25, 0.0, 1.0)

    max_shift_px = rx * 0.34
    core_weight = np.clip((1.0 - r2) / 0.35, 0.0, 1.0)
    shift_u_px = -gaze * max_shift_px * core_weight

    src_x = xx + shift_u_px * cos_t
    src_y = yy + shift_u_px * sin_t

    gaze_patch = cv2.remap(
        rgb_graded,
        src_x,
        src_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    orig_patch = rgb_graded[y0:y1, x0:x1].astype(np.float32)
    blended = orig_patch * (1.0 - socket_mask[..., None]) + gaze_patch * socket_mask[..., None]

    if blink > 0.01:
        lid_v = -1.05 + blink * 1.98
        covered = (v < lid_v) & (r2 <= 1.15)

        if np.any(covered):
            target_v = -1.25 + (v - lid_v) * 0.35
            dv_px = (target_v - v) * ry
            lid_src_x = xx - dv_px * sin_t
            lid_src_y = yy + dv_px * cos_t

            lid_patch = cv2.remap(
                rgb_graded,
                lid_src_x,
                lid_src_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)

            edge_dist = np.abs(v - lid_v)
            lash_shade = 1.0 - 0.38 * np.exp(-(edge_dist * edge_dist) / 0.035)
            lid_patch *= lash_shade[..., None]

            lid_alpha = np.clip((lid_v - v) / 0.18, 0.0, 1.0) * socket_mask
            blended = blended * (1.0 - lid_alpha[..., None]) + lid_patch * lid_alpha[..., None]

    out = rgb_graded.copy()
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def quantize_grid_cells(grid_rgb: np.ndarray, grid_alpha: np.ndarray):
    rows, cols, _ = grid_rgb.shape
    ramp_len = len(GLYPH_RAMP)
    cells = []

    for gy in range(rows):
        for gx in range(cols):
            a_val = grid_alpha[gy, gx] / 255.0
            if a_val < 0.20:
                continue

            edge_boost = min(1.0, a_val * 1.25)
            r, g, b = grid_rgb[gy, gx].astype(np.float32) * edge_boost
            lum = float(np.clip((0.299 * r + 0.587 * g + 0.114 * b) / 255.0, 0.0, 1.0))

            mapped_lum = 0.20 + lum * 0.80
            ch_idx = min(ramp_len - 1, int(round(mapped_lum * (ramp_len - 1))))
            hex_color = quantize_hex(np.array([r, g, b]))

            cells.append(
                {
                    "x": gx,
                    "y": gy,
                    "ch": ch_idx,
                    "c": hex_color,
                    "b": round(lum, 2),
                }
            )
    return cells


def build_portrait_json(rgba: np.ndarray, landmarks: dict, out_path: Path):
    print("[3/4] Building high-contrast character matrix & real-pixel eye frames...")
    h, w, _ = rgba.shape
    rows = max(24, int(round((h / w) * GRID_COLS / CELL_ASPECT)))

    rgb_graded = enhance_portrait_grade(rgba[:, :, :3])
    alpha_full = rgba[:, :, 3]

    grid_rgb_base = cv2.resize(rgb_graded, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)
    grid_alpha = cv2.resize(alpha_full, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)

    scale_x = GRID_COLS / w
    scale_y = rows / h
    tilt = landmarks["tilt_angle"]
    cos_t = math.cos(tilt)
    sin_t = math.sin(tilt)

    eye_grid_coords = {1: [], 2: []}
    eye_lookup = {}

    for eye in landmarks["eyes"]:
        eid = eye["id"]
        ecx = eye["cx"] * scale_x
        ecy = eye["cy"] * scale_y
        erx = max(2.2, eye["rx"] * scale_x * 1.15)
        ery = max(1.4, eye["ry"] * scale_y * 1.22)

        for gy in range(rows):
            for gx in range(GRID_COLS):
                dx = gx - ecx
                dy = gy - ecy
                u = (dx * cos_t + dy * sin_t) / erx
                v = (-dx * sin_t + dy * cos_t) / ery
                if u * u + v * v <= 1.05:
                    eye_grid_coords[eid].append((gx, gy))
                    eye_lookup[(gx, gy)] = eid

    base_cells = quantize_grid_cells(grid_rgb_base, grid_alpha)
    for c in base_cells:
        eid = eye_lookup.get((c["x"], c["y"]), 0)
        if eid != 0:
            c["eye"] = eid

    gaze_values = [round(-1.0 + i * (2.0 / 12), 3) for i in range(13)]
    blink_values = [0.16, 0.34, 0.52, 0.70, 0.85, 0.95, 1.0]
    ramp_len = len(GLYPH_RAMP)

    def extract_eye_patch_cells(mod_rgb: np.ndarray):
        mod_grid = cv2.resize(mod_rgb, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)
        out_eyes = {}
        for eid in (1, 2):
            patch = []
            for gx, gy in eye_grid_coords[eid]:
                r, g, b = mod_grid[gy, gx].astype(np.float32)
                lum = float(np.clip((0.299 * r + 0.587 * g + 0.114 * b) / 255.0, 0.0, 1.0))
                mapped_lum = 0.20 + lum * 0.80
                ch_idx = min(ramp_len - 1, int(round(mapped_lum * (ramp_len - 1))))
                patch.append(
                    {
                        "x": gx,
                        "y": gy,
                        "ch": ch_idx,
                        "c": quantize_hex(np.array([r, g, b])),
                    }
                )
            out_eyes[str(eid)] = patch
        return out_eyes

    gaze_frames = []
    for g_val in gaze_values:
        frame_rgb = rgb_graded
        for eye in landmarks["eyes"]:
            frame_rgb = synthesize_real_eye_state(frame_rgb, eye, tilt, g_val, 0.0)
        gaze_frames.append({"gaze": g_val, "eyes": extract_eye_patch_cells(frame_rgb)})

    blink_frames = []
    for b_val in blink_values:
        frame_rgb = rgb_graded
        for eye in landmarks["eyes"]:
            frame_rgb = synthesize_real_eye_state(frame_rgb, eye, tilt, 0.0, b_val)
        blink_frames.append({"blink": b_val, "eyes": extract_eye_patch_cells(frame_rgb)})

    payload = {
        "cols": GRID_COLS,
        "rows": rows,
        "cellAspect": CELL_ASPECT,
        "glyphs": list(GLYPH_RAMP),
        "eyeMeta": {
            "tiltAngle": round(tilt, 4),
            "gazeFrames": gaze_frames,
            "blinkFrames": blink_frames,
        },
        "cells": base_cells,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(f"[4/4] Done! Exported {len(base_cells)} bright cutout characters to {out_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_portrait.py <path_to_cutout.png>")
        sys.exit(1)

    photo_path = Path(sys.argv[1]).expanduser().resolve()
    if not photo_path.exists():
        print(f"Error: File not found -> {photo_path}")
        sys.exit(1)

    out_path = Path(__file__).resolve().parent.parent / "data" / "portrait_data.json"
    cutout_rgba = load_precutout_image(photo_path)
    landmarks = detect_eye_landmarks(cutout_rgba[:, :, :3], cutout_rgba[:, :, 3], photo_path.parent)
    build_portrait_json(cutout_rgba, landmarks, out_path)


if __name__ == "__main__":
    main()