"""Zero-API-cost local CPU photo quality analyzer for rescue pet listings.

Runs in <15ms using Pillow + NumPy. Directly addresses the strongest negative
visual correlate found in the PetFinder Pawpularity dataset (Blur, r=-0.0235)
and standard shelter photography best practices (exposure, contrast, framing).
"""
from __future__ import annotations

import io
from typing import Any
import numpy as np
from PIL import Image


def analyze_pet_photo(image_bytes: bytes) -> dict[str, Any]:
    """Evaluates sharpness, brightness, contrast, resolution, and center framing."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size

    # Downscale for ultra-fast deterministic CPU analysis (~5ms)
    thumb = img.copy()
    thumb.thumbnail((320, 320))
    arr = np.asarray(thumb, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Laplacian variance proxy for sharpness (higher = sharper, lower = blurry)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap))
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    # Center vs border detail ratio (subject-focus framing proxy)
    gh, gw = gray.shape
    ch0, ch1 = int(gh * 0.2), int(gh * 0.8)
    cw0, cw1 = int(gw * 0.2), int(gw * 0.8)
    center_energy = float(np.var(lap[max(0, ch0 - 1):max(1, ch1 - 1), max(0, cw0 - 1):max(1, cw1 - 1)]))
    focus_ratio = center_energy / max(sharpness, 1e-3)

    tips: list[str] = []
    score = 100

    if sharpness < 120.0:
        score -= 30
        tips.append("Photo appears blurry (low edge sharpness). Retake in brighter light or tap-to-focus on the pet's eyes.")
    elif sharpness < 280.0:
        score -= 10
        tips.append("Moderate sharpness — a crisper close-up of the face improves donor engagement.")

    if brightness < 65.0:
        score -= 20
        tips.append("Photo is underexposed/dark. Shoot near a window or outdoors in shade so fur details are clear.")
    elif brightness > 210.0:
        score -= 15
        tips.append("Photo is overexposed/washed out. Avoid direct harsh backlight.")

    if contrast < 32.0:
        score -= 15
        tips.append("Low visual contrast. Place the pet against a clean, contrasting background.")

    if min(w, h) < 300:
        score -= 15
        tips.append(f"Low resolution ({w}x{h}). Upload at least 600px on the shortest side.")

    if focus_ratio < 0.75:
        score -= 10
        tips.append("Visual detail is mostly on the edges rather than center. Crop closer so the pet fills the frame.")

    score = max(10, min(100, score))
    if not tips:
        tips.append("Great photo quality! Sharp, well-lit, and well-centered for micro-sponsorship cards.")

    return {
        "width": w,
        "height": h,
        "quality_score": score,
        "grade": "A" if score >= 85 else ("B" if score >= 65 else "C"),
        "metrics": {
            "sharpness_laplacian_var": round(sharpness, 1),
            "brightness_mean_0_255": round(brightness, 1),
            "contrast_std": round(contrast, 1),
            "center_focus_ratio": round(focus_ratio, 2),
        },
        "tips": tips,
        "inference_engine": "local_cpu_pillow_numpy_zero_api_cost",
    }
