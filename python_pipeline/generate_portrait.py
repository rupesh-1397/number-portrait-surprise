"""
Living Character Portrait Pipeline
----------------------------------
1. Removes background completely using human-segmentation neural network (rembg)
   with alpha matting so only the person cutout remains on pure #000000 black.
2. Detects facial & iris landmarks (MediaPipe Face Mesh) and calculates exact
   head tilt angle and normalized (u, v) eye socket coordinates.
3. Maps luminance & boosted warm RGB colors into a dense alphanumeric/symbol
   matrix and exports compact JSON to ../data/portrait_data.json.

Usage:
    python generate_portrait.py path/to/photo.jpg
"""

import json
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from rembg import new_session, remove

# Ordered from sparse/darkest to dense/brightest (numbers, letters, symbols)
GLYPH_RAMP = ".:;-~=+*1i7cvunxrjftLCJUYXZO0Qoahkbdpqwm#WMB8&%$@"
GRID_COLS = 112
CELL_ASPECT = 1.05  # Slightly taller than wide to match monospace proportions


def quantize_hex(rgb: np.ndarray) -> str:
    """Quantize RGB to clean 5-bit per channel hex so the GPU atlas stays compact."""
    r = int(np.clip((int(rgb[0]) // 8) * 8, 0, 255))
    g = int(np.clip((int(rgb[1]) // 8) * 8, 0, 255))
    b = int(np.clip((int(rgb[2]) // 8) * 8, 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def extract_clean_cutout(image_path: Path) -> np.ndarray:
    """Remove background cleanly and isolate only the subject cutout (RGBA)."""
    print("[1/4] Removing background & isolating subject cutout...")
    src_pil = Image.open(image_path).convert("RGB")

    # u2net_human_seg excels at portraits, wispy hair, hands, and clothing
    session = new_session("u2net_human_seg")
    cutout_pil = remove(
        src_pil,
        session=session,
        alpha_matting=True,
        alpha_matting_foreground_threshold=235,
        alpha_matting_background_threshold=18,
        alpha_matting_erode_size=8,
    )

    rgba = np.array(cutout_pil)
    alpha = rgba[:, :, 3]

    # Remove any detached background specks via connected components
    binary = (alpha > 45).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep_mask = (labels == largest_label).astype(np.uint8) * 255
        alpha = cv2.bitwise_and(alpha, keep_mask)

    # Smooth outer silhouette edge so cutout blends cleanly onto pure black
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    rgba[:, :, 3] = alpha

    # Tight crop around subject with small clean margin
    ys, xs = np.where(alpha > 25)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("Could not detect subject foreground in image.")

    h, w = alpha.shape
    pad_x = int((xs.max() - xs.min()) * 0.04)
    pad_y = int((ys.max() - ys.min()) * 0.04)
    x0 = max(0, xs.min() - pad_x)
    y0 = max(0, ys.min() - pad_y)
    x1 = min(w, xs.max() + pad_x)
    y1 = min(h, ys.max() + pad_y)

    return rgba[y0:y1, x0:x1]


def detect_eye_landmarks(rgb: np.ndarray):
    """Detect eye contours, iris centers, and head tilt angle via MediaPipe."""
    print("[2/4] Detecting facial & iris landmarks...")
    h, w, _ = rgb.shape

    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            "Please install standard mediapipe (pip install mediapipe==0.10.14) "
            "for Face Mesh landmark extraction."
        )

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        raise RuntimeError("No face detected in the photo. Ensure the face is clearly visible.")

    lm = results.multi_face_landmarks[0].landmark

    def pt(idx):
        return np.array([lm[idx].x * w, lm[idx].y * h], dtype=np.float32)

    # Viewer's left eye (subject's right eye)
    left_eye_outer = pt(33)
    left_eye_inner = pt(133)
    left_eye_poly = np.array(
        [pt(i) for i in [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]],
        dtype=np.float32,
    )
    left_iris_center = pt(468)
    left_iris_r = float(np.mean([np.linalg.norm(pt(i) - left_iris_center) for i in [469, 470, 471, 472]]))

    # Viewer's right eye (subject's left eye)
    right_eye_inner = pt(362)
    right_eye_outer = pt(263)
    right_eye_poly = np.array(
        [pt(i) for i in [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]],
        dtype=np.float32,
    )
    right_iris_center = pt(473)
    right_iris_r = float(np.mean([np.linalg.norm(pt(i) - right_iris_center) for i in [474, 475, 476, 477]]))

    # Head tilt angle across outer eye corners
    eye_vec = right_eye_outer - left_eye_outer
    tilt_angle = float(math.atan2(eye_vec[1], eye_vec[0]))

    return {
        "tilt_angle": tilt_angle,
        "eyes": [
            {
                "id": 1,
                "outer": left_eye_outer,
                "inner": left_eye_inner,
                "poly": left_eye_poly,
                "iris_center": left_iris_center,
                "iris_r": left_iris_r,
            },
            {
                "id": 2,
                "outer": right_eye_outer,
                "inner": right_eye_inner,
                "poly": right_eye_poly,
                "iris_center": right_iris_center,
                "iris_r": right_iris_r,
            },
        ],
    }


def enhance_portrait_grade(rgb: np.ndarray) -> np.ndarray:
    """Apply subtle local contrast & warm tonal boost so characters pop on #000."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)

    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    # Slight vibrancy & warm highlight lift
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.16, 0, 255)
    hsv[:, :, 2] = np.clip(np.power(hsv[:, :, 2] / 255.0, 0.92) * 255.0, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def build_portrait_json(rgba: np.ndarray, landmarks: dict, out_path: Path):
    print("[3/4] Quantizing cutout into character & living-eye matrices...")
    h, w, _ = rgba.shape
    rows = max(24, int(round((h / w) * GRID_COLS / CELL_ASPECT)))

    rgb_graded = enhance_portrait_grade(rgba[:, :, :3])
    alpha_full = rgba[:, :, 3]

    # Resize to character grid dimensions
    grid_rgb = cv2.resize(rgb_graded, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)
    grid_alpha = cv2.resize(alpha_full, (GRID_COLS, rows), interpolation=cv2.INTER_AREA)

    scale_x = GRID_COLS / w
    scale_y = rows / h
    tilt = landmarks["tilt_angle"]
    cos_t = math.cos(tilt)
    sin_t = math.sin(tilt)

    # Pre-rasterize eye polygons in grid coordinates
    eye_masks = {}
    eye_params = {}
    for eye in landmarks["eyes"]:
        poly_grid = np.zeros_like(eye["poly"])
        poly_grid[:, 0] = eye["poly"][:, 0] * scale_x
        poly_grid[:, 1] = eye["poly"][:, 1] * scale_y

        # Slight vertical expansion (1.18x) so eyelids & lashes are smoothly captured
        center = poly_grid.mean(axis=0)
        poly_expanded = center + (poly_grid - center) * np.array([1.06, 1.22])

        mask = np.zeros((rows, GRID_COLS), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(poly_expanded).astype(np.int32)], 255)
        eye_masks[eye["id"]] = mask

        rx = max(2.2, np.linalg.norm((eye["outer"] - eye["inner"]) * [scale_x, scale_y]) * 0.52)
        ry = max(1.3, rx * 0.44)
        eye_params[eye["id"]] = {
            "cx": float(center[0]),
            "cy": float(center[1]),
            "rx": float(rx),
            "ry": float(ry),
        }

    cells = []
    ramp_len = len(GLYPH_RAMP)

    for gy in range(rows):
        for gx in range(GRID_COLS):
            a_val = grid_alpha[gy, gx] / 255.0
            if a_val < 0.22:
                continue  # Pure black cutout background -> skip completely

            r, g, b = grid_rgb[gy, gx].astype(np.float32) * a_val
            lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
            lum = float(np.clip(lum, 0.0, 1.0))

            ch_idx = min(ramp_len - 1, int(round(lum * (ramp_len - 1))))
            hex_color = quantize_hex(np.array([r, g, b]))

            eye_id = 0
            u_val = 0.0
            v_val = 0.0

            for eid, mask in eye_masks.items():
                if mask[gy, gx] > 0:
                    eye_id = eid
                    p = eye_params[eid]
                    dx = gx - p["cx"]
                    dy = gy - p["cy"]
                    u_val = round((dx * cos_t + dy * sin_t) / p["rx"], 3)
                    v_val = round((-dx * sin_t + dy * cos_t) / p["ry"], 3)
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

    # Build clean movable Iris + Specular Catchlight clusters for each eye
    irises_out = []
    for eye in landmarks["eyes"]:
        icx = float(eye["iris_center"][0] * scale_x)
        icy = float(eye["iris_center"][1] * scale_y)
        ir = max(1.4, float(eye["iris_r"] * scale_x * 0.95))
        p = eye_params[eye["id"]]

        iris_cells = []
        min_gx = max(0, int(math.floor(icx - ir - 1)))
        max_gx = min(GRID_COLS - 1, int(math.ceil(icx + ir + 1)))
        min_gy = max(0, int(math.floor(icy - ir - 1)))
        max_gy = min(rows - 1, int(math.ceil(icy + ir + 1)))

        for gy in range(min_gy, max_gy + 1):
            for gx in range(min_gx, max_gx + 1):
                dist = math.hypot(gx - icx, (gy - icy) * CELL_ASPECT)
                if dist <= ir:
                    # Crisp bright catchlight slightly upper-left of pupil center
                    catch_dist = math.hypot(gx - (icx - ir * 0.28), gy - (icy - ir * 0.25))
                    if catch_dist <= max(0.65, ir * 0.34):
                        iris_cells.append({"x": gx, "y": gy, "ch": ramp_len - 2, "c": "#f7efec"})
                    elif dist <= ir * 0.55:
                        # Deep pupil core
                        iris_cells.append({"x": gx, "y": gy, "ch": 8, "c": "#201412"})
                    else:
                        # Rich dark-brown iris ring
                        iris_cells.append({"x": gx, "y": gy, "ch": 14, "c": "#3a231c"})

        max_travel = max(0.8, p["rx"] * 0.42)
        irises_out.append(
            {
                "id": eye["id"],
                "socketCenterX": round(p["cx"], 2),
                "socketCenterY": round(p["cy"], 2),
                "socketRx": round(p["rx"], 2),
                "socketRy": round(p["ry"], 2),
                "maxTravel": round(max_travel, 2),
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
    landmarks = detect_eye_landmarks(cutout_rgba[:, :, :3])
    build_portrait_json(cutout_rgba, landmarks, out_path)


if __name__ == "__main__":
    main()
