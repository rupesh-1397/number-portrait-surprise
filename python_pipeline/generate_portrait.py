"""
Living Character Portrait Pipeline (OpenCV 5.x & Python 3.15 Compatible)
------------------------------------------------------------------------
1. Isolates the person cutout on pure #000000 black via GrabCut segmentation.
2. Detects both iris centers, eye socket bounds, and head tilt angle via
   center-surround iris contrast geometry (no CascadeClassifier required).
3. Exports compact character & living-eye JSON to ../data/portrait_data.json.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

GLYPH_RAMP = ".:;-~=+*1i7cvunxrjftLCJUYXZO0Qoahkbdpqwm#WMB8&%$@"
GRID_COLS = 112
CELL_ASPECT = 1.05


def quantize_hex(rgb: np.ndarray) -> str:
    r = int(np.clip((int(rgb[0]) // 8) * 8, 0, 255))
    g = int(np.clip((int(rgb[1]) // 8) * 8, 0, 255))
    b = int(np.clip((int(rgb[2]) // 8) * 8, 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def extract_clean_cutout(image_path: Path) -> np.ndarray:
    print("[1/4] Removing background & isolating subject cutout...")
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise RuntimeError(f"Could not read image file: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    border_x = max(8, int(w * 0.05))
    border_y = max(8, int(h * 0.05))
    gc_mask[:border_y, :] = cv2.GC_BGD
    gc_mask[:, :border_x] = cv2.GC_BGD
    gc_mask[:, w - border_x :] = cv2.GC_BGD

    fg_x0, fg_x1 = int(w * 0.22), int(w * 0.78)
    fg_y0, fg_y1 = int(h * 0.10), int(h * 0.99)
    gc_mask[fg_y0:fg_y1, fg_x0:fg_x1] = cv2.GC_PR_FGD

    core_x0, core_x1 = int(w * 0.32), int(w * 0.68)
    core_y0, core_y1 = int(h * 0.20), int(h * 0.95)
    gc_mask[core_y0:core_y1, core_x0:core_x1] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 6, cv2.GC_INIT_WITH_MASK)

    fg_binary = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_binary)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_binary = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(fg_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(fg_binary)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)

    alpha = cv2.GaussianBlur(filled_mask, (7, 7), 0)
    rgba = np.dstack([rgb, alpha])

    ys, xs = np.where(alpha > 30)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("Could not isolate foreground subject.")

    pad_x = int((xs.max() - xs.min()) * 0.04)
    pad_y = int((ys.max() - ys.min()) * 0.04)
    x0 = max(0, xs.min() - pad_x)
    y0 = max(0, ys.min() - pad_y)
    x1 = min(w, xs.max() + pad_x)
    y1 = min(h, ys.max() + pad_y)

    cropped = rgba[y0:y1, x0:x1]
    preview_bgr = cv2.cvtColor(cropped, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(image_path.parent / "cutout_preview.png"), preview_bgr)
    return cropped


def detect_eye_landmarks(rgb: np.ndarray, alpha: np.ndarray):
    """
    Detect both iris centers using horizontal sclera-iris-sclera contrast
    inside the upper face skin region (works on any OpenCV version).
    """
    print("[2/4] Detecting facial & iris landmarks...")
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Smooth slightly to ignore single-pixel noise/catchlights during coarse search
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Estimate iris radius relative to portrait width (~3.2% of cutout width)
    est_r = max(4, int(round(w * 0.032)))
    flank_dx = max(6, int(round(est_r * 1.65)))

    # Search inside upper-central portrait region where eyes are located
    y_min = max(est_r + 2, int(h * 0.14))
    y_max = min(h - est_r - 2, int(h * 0.48))
    x_min = max(flank_dx + 2, int(w * 0.22))
    x_max = min(w - flank_dx - 2, int(w * 0.78))

    # Build horizontal center-surround response:
    # Brighter sclera on left & right minus dark iris in the center
    center_patch = blur[y_min:y_max, x_min:x_max]
    left_flank = blur[y_min:y_max, x_min - flank_dx : x_max - flank_dx]
    right_flank = blur[y_min:y_max, x_min + flank_dx : x_max + flank_dx]

    # Require center to be genuinely dark and inside the cutout foreground
    fg_mask = (alpha[y_min:y_max, x_min:x_max] > 180).astype(np.float32)
    darkness_weight = np.clip((165.0 - center_patch) / 165.0, 0.0, 1.0) ** 1.6
    flank_contrast = np.maximum(0.0, 0.5 * (left_flank + right_flank) - center_patch)

    score_map = flank_contrast * darkness_weight * fg_mask

    mid_col = (x_max - x_min) // 2

    def find_eye_in_half(col_start: int, col_end: int, fallback_x_ratio: float, fallback_y_ratio: float):
        sub = score_map[:, col_start:col_end]
        if sub.size == 0 or float(np.max(sub)) <= 0.0:
            cx = w * fallback_x_ratio
            cy = h * fallback_y_ratio
        else:
            py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
            coarse_x = x_min + col_start + px
            coarse_y = y_min + py

            # Refine to exact darkness-weighted centroid around iris core
            win_x = max(5, int(round(est_r * 1.35)))
            win_y = max(4, int(round(est_r * 1.05)))
            ix0 = max(0, coarse_x - win_x)
            ix1 = min(w, coarse_x + win_x + 1)
            iy0 = max(0, coarse_y - win_y)
            iy1 = min(h, coarse_y + win_y + 1)

            patch = gray[iy0:iy1, ix0:ix1]
            w_map = np.power(np.maximum(0.0, 255.0 - patch), 3.0)
            total_w = float(np.sum(w_map))
            if total_w > 0:
                yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
                cx = float(np.sum(xx * w_map) / total_w)
                cy = float(np.sum(yy * w_map) / total_w)
            else:
                cx, cy = float(coarse_x), float(coarse_y)

        eye_rx = max(12.0, w * 0.072)
        eye_ry = max(6.0, eye_rx * 0.48)
        iris_r = max(4.0, eye_rx * 0.45)
        return {
            "cx": cx,
            "cy": cy,
            "rx": eye_rx,
            "ry": eye_ry,
            "iris_r": iris_r,
        }

    left_eye = find_eye_in_half(0, mid_col, 0.37, 0.31)
    right_eye = find_eye_in_half(mid_col, x_max - x_min, 0.62, 0.25)

    # Scale eye socket dimensions proportionally to detected inter-pupillary distance
    ipd = math.hypot(right_eye["cx"] - left_eye["cx"], right_eye["cy"] - left_eye["cy"])
    if ipd > w * 0.12:
        scaled_rx = ipd * 0.26
        scaled_ry = scaled_rx * 0.48
        scaled_iris = scaled_rx * 0.46
        for e in (left_eye, right_eye):
            e["rx"] = scaled_rx
            e["ry"] = scaled_ry
            e["iris_r"] = scaled_iris

    tilt_angle = float(
        math.atan2(right_eye["cy"] - left_eye["cy"], right_eye["cx"] - left_eye["cx"])
    )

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
    clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    hsv = cv2.cvtColor(enhanced, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.15, 0, 255)
    hsv[:, :, 2] = np.clip(np.power(hsv[:, :, 2] / 255.0, 0.92) * 255.0, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def build_portrait_json(rgba: np.ndarray, landmarks: dict, out_path: Path):
    print("[3/4] Quantizing cutout into character & living-eye matrices...")
    h, w, _ = rgba.shape
    rows = max(24, int(round((h / w) * GRID_COLS / CELL_ASPECT)))

    rgb_graded = enhance_portrait_grade(rgba[:, :, :3])
    alpha_full = rgba[:, :, 3]

    grid_rgb = cv2.resize(rgb_graded, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)
    grid_alpha = cv2.resize(alpha_full, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)

    scale_x = GRID_COLS / w
    scale_y = rows / h
    tilt = landmarks["tilt_angle"]
    cos_t = math.cos(tilt)
    sin_t = math.sin(tilt)

    eye_params = {}
    for eye in landmarks["eyes"]:
        eye_params[eye["id"]] = {
            "cx": float(eye["cx"] * scale_x),
            "cy": float(eye["cy"] * scale_y),
            "rx": max(2.2, float(eye["rx"] * scale_x)),
            "ry": max(1.3, float(eye["ry"] * scale_y)),
            "iris_r": max(1.3, float(eye["iris_r"] * scale_x)),
        }

    cells = []
    ramp_len = len(GLYPH_RAMP)

    for gy in range(rows):
        for gx in range(GRID_COLS):
            a_val = grid_alpha[gy, gx] / 255.0
            if a_val < 0.22:
                continue

            r, g, b = grid_rgb[gy, gx].astype(np.float32) * a_val
            lum = float(np.clip((0.299 * r + 0.587 * g + 0.114 * b) / 255.0, 0.0, 1.0))

            ch_idx = min(ramp_len - 1, int(round(lum * (ramp_len - 1))))
            hex_color = quantize_hex(np.array([r, g, b]))

            eye_id = 0
            u_val = 0.0
            v_val = 0.0

            for eid, p in eye_params.items():
                dx = gx - p["cx"]
                dy = gy - p["cy"]
                u = (dx * cos_t + dy * sin_t) / p["rx"]
                v = (-dx * sin_t + dy * cos_t) / p["ry"]
                if u * u + v * v <= 1.04:
                    eye_id = eid
                    u_val = round(u, 3)
                    v_val = round(v, 3)
                    break

            cell_obj = {
                "x": gx,
                "y": gy,
                "ch": ch_idx,
                "c": hex_color,
                "b": round(lum, 2),
            }
            if eye_id != 0:
                cell_obj["eye"] = eye_id
                cell_obj["u"] = u_val
                cell_obj["v"] = v_val

            cells.append(cell_obj)

    irises_out = []
    for eye in landmarks["eyes"]:
        p = eye_params[eye["id"]]
        icx, icy, ir = p["cx"], p["cy"], p["iris_r"]

        iris_cells = []
        min_gx = max(0, int(math.floor(icx - ir - 1)))
        max_gx = min(GRID_COLS - 1, int(math.ceil(icx + ir + 1)))
        min_gy = max(0, int(math.floor(icy - ir - 1)))
        max_gy = min(rows - 1, int(math.ceil(icy + ir + 1)))

        for gy in range(min_gy, max_gy + 1):
            for gx in range(min_gx, max_gx + 1):
                dist = math.hypot(gx - icx, (gy - icy) * CELL_ASPECT)
                if dist <= ir:
                    catch_dist = math.hypot(gx - (icx - ir * 0.28), gy - (icy - ir * 0.25))
                    if catch_dist <= max(0.65, ir * 0.34):
                        iris_cells.append({"x": gx, "y": gy, "ch": ramp_len - 2, "c": "#f7efec"})
                    elif dist <= ir * 0.55:
                        iris_cells.append({"x": gx, "y": gy, "ch": 8, "c": "#201412"})
                    else:
                        iris_cells.append({"x": gx, "y": gy, "ch": 14, "c": "#3a231c"})

        irises_out.append(
            {
                "id": eye["id"],
                "socketCenterX": round(p["cx"], 2),
                "socketCenterY": round(p["cy"], 2),
                "socketRx": round(p["rx"], 2),
                "socketRy": round(p["ry"], 2),
                "maxTravel": round(max(0.8, p["rx"] * 0.42), 2),
                "cells": iris_cells,
            }
        )

    payload = {
        "cols": GRID_COLS,
        "rows": rows,
        "cellAspect": CELL_ASPECT,
        "glyphs": list(GLYPH_RAMP),
        "eyeMeta": {
            "tiltAngle": round(tilt, 4),
            "irises": irises_out,
        },
        "cells": cells,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(f"[4/4] Done! Exported {len(cells)} cutout characters to {out_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_portrait.py <path_to_photo.jpg>")
        sys.exit(1)

    photo_path = Path(sys.argv[1]).expanduser().resolve()
    if not photo_path.exists():
        print(f"Error: File not found -> {photo_path}")
        sys.exit(1)

    out_path = Path(__file__).resolve().parent.parent / "data" / "portrait_data.json"
    cutout_rgba = extract_clean_cutout(photo_path)
    landmarks = detect_eye_landmarks(cutout_rgba[:, :, :3], cutout_rgba[:, :, 3])
    build_portrait_json(cutout_rgba, landmarks, out_path)


if __name__ == "__main__":
    main()