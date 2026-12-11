"""Extract per-photo and daily color features (7 variations) from phone photos."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage import color as skcolor


DEFAULT_PHOTOS_DIR = Path("photos")
DEFAULT_START_DATE = "2026-08-21"
DEFAULT_END_DATE = "2026-12-09"
RESIZE_DIM = 120  # Divisible by 3 for exact top-third / bottom-third slicing
MAX_KMEANS_PIXELS_PER_DAY = 25_000


def parse_photo_date(path: Path) -> str | None:
    """Extract 'YYYY-MM-DD' from filenames starting with 'YYYYMMDD'."""
    stem_prefix = path.name[:8]
    if len(stem_prefix) == 8 and stem_prefix.isdigit():
        return f"{stem_prefix[:4]}-{stem_prefix[4:6]}-{stem_prefix[6:8]}"
    return None


def list_photos(
    photos_dir: Path | str = DEFAULT_PHOTOS_DIR,
    start_date: str | None = DEFAULT_START_DATE,
    end_date: str | None = DEFAULT_END_DATE,
) -> list[tuple[str, Path]]:
    """Return sorted (date_str, path) pairs for .jpg photos in the date range."""
    root = Path(photos_dir)
    items: list[tuple[str, Path]] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".jpg":
            continue
        date_str = parse_photo_date(path)
        if not date_str:
            continue
        if start_date and date_str < start_date:
            continue
        if end_date and date_str > end_date:
            continue
        items.append((date_str, path))
    return items


def load_resized_rgb(image_path: Path, size: int = RESIZE_DIM) -> np.ndarray:
    """Load an image with EXIF orientation applied and resize to (size, size, 3) float [0, 1]."""
    with Image.open(image_path) as im:
        im.draft("RGB", (size * 2, size * 2))
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        resized = oriented.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def _rgb01_to_u8(rgb01: np.ndarray) -> tuple[int, int, int]:
    """Clamp float [0, 1] RGB triplet and convert to integer (0..255)."""
    clipped = np.clip(rgb01, 0.0, 1.0)
    vals = np.rint(clipped * 255.0).astype(int)
    return int(vals[0]), int(vals[1]), int(vals[2])


def _compute_circular_hue_and_entropy(
    hsv_pixels: np.ndarray,
    sat_threshold: float = 0.15,
    val_threshold: float = 0.10,
    n_bins: int = 24,
) -> tuple[float, float, float]:
    """Compute saturation-weighted circular mean Hue (deg), vector length R, and Hue entropy (bits)."""
    h = hsv_pixels[:, 0]
    s = hsv_pixels[:, 1]
    v = hsv_pixels[:, 2]

    mask = (s >= sat_threshold) & (v >= val_threshold)
    if np.any(mask):
        h_sel = h[mask]
        weights = s[mask]
    else:
        h_sel = h
        weights = np.ones_like(h)

    angles = 2.0 * np.pi * h_sel
    w_sum = float(np.sum(weights))
    cos_mean = float(np.sum(weights * np.cos(angles)) / w_sum)
    sin_mean = float(np.sum(weights * np.sin(angles)) / w_sum)

    circ_rad = float(np.arctan2(sin_mean, cos_mean) % (2.0 * np.pi))
    circ_deg = float(np.degrees(circ_rad))
    resultant_r = float(np.hypot(cos_mean, sin_mean))

    hist, _ = np.histogram(h_sel, bins=n_bins, range=(0.0, 1.0), weights=weights)
    total = float(np.sum(hist))
    if total <= 0.0:
        return circ_deg, resultant_r, 0.0
    probs = hist / total
    nonzero = probs[probs > 0.0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    return circ_deg, resultant_r, entropy


def _compute_kmeans_palette(
    lab_pixels: np.ndarray,
    k: int = 3,
    seed: int = 42,
) -> list[tuple[tuple[int, int, int], float]]:
    """Cluster pixels in CIELAB into k dominant colors sorted descending by share."""
    n_pix = len(lab_pixels)
    if n_pix > MAX_KMEANS_PIXELS_PER_DAY:
        idx = np.linspace(0, n_pix - 1, MAX_KMEANS_PIXELS_PER_DAY, dtype=int)
        sample = lab_pixels[idx]
    else:
        sample = lab_pixels

    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(
        np.ascontiguousarray(sample, dtype=np.float32),
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    flat_labels = labels.ravel()
    counts = np.bincount(flat_labels, minlength=k)
    shares = counts / float(len(flat_labels))

    centers_rgb01 = skcolor.lab2rgb(centers.reshape(1, k, 3)).reshape(k, 3)
    order = np.argsort(-shares)
    return [(_rgb01_to_u8(centers_rgb01[i]), float(shares[i])) for i in order]


def _calendar_dates(start_date: str, end_date: str) -> list[str]:
    """Generate inclusive list of ISO dates from start_date to end_date."""
    cur = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    days: list[str] = []
    while cur <= end:
        days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def compute_photo_and_daily_colors(
    photos_dir: Path | str = DEFAULT_PHOTOS_DIR,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-photo summaries and 7 daily color variations across the full calendar range.

    Returns:
        (photo_df, daily_df) where daily_df contains all calendar days from start_date
        to end_date in chronological order (days without photos have photo_count=0 and NaN colors).
    """
    photo_items = list_photos(photos_dir, start_date=start_date, end_date=end_date)

    by_date: dict[str, list[Path]] = {}
    for date_str, path in photo_items:
        by_date.setdefault(date_str, []).append(path)

    photo_records: list[dict[str, object]] = []
    daily_records: list[dict[str, object]] = []

    third = RESIZE_DIM // 3

    for date_str in _calendar_dates(start_date, end_date):
        paths = by_date.get(date_str, [])
        if not paths:
            daily_records.append({"date": date_str, "photo_count": 0})
            continue

        day_rgb_list: list[np.ndarray] = []
        day_hsv_list: list[np.ndarray] = []
        day_lab_list: list[np.ndarray] = []
        day_top_rgb: list[np.ndarray] = []
        day_bot_rgb: list[np.ndarray] = []
        day_top_lab: list[np.ndarray] = []
        day_bot_lab: list[np.ndarray] = []

        per_photo_rgb: list[np.ndarray] = []
        per_photo_hsv: list[np.ndarray] = []
        per_photo_lab: list[np.ndarray] = []

        for path in paths:
            rgb = load_resized_rgb(path, size=RESIZE_DIM)
            hsv = skcolor.rgb2hsv(rgb)
            lab = skcolor.rgb2lab(rgb)

            rgb_flat = rgb.reshape(-1, 3)
            hsv_flat = hsv.reshape(-1, 3)
            lab_flat = lab.reshape(-1, 3)

            day_rgb_list.append(rgb_flat)
            day_hsv_list.append(hsv_flat)
            day_lab_list.append(lab_flat)

            p_rgb_mean = rgb_flat.mean(axis=0)
            p_hsv_mean = hsv_flat.mean(axis=0)
            p_lab_mean = lab_flat.mean(axis=0)

            per_photo_rgb.append(p_rgb_mean)
            per_photo_hsv.append(p_hsv_mean)
            per_photo_lab.append(p_lab_mean)

            top_rgb = rgb[:third, :, :].mean(axis=(0, 1))
            bot_rgb = rgb[2 * third :, :, :].mean(axis=(0, 1))
            top_lab = lab[:third, :, :].mean(axis=(0, 1))
            bot_lab = lab[2 * third :, :, :].mean(axis=(0, 1))

            day_top_rgb.append(top_rgb)
            day_bot_rgb.append(bot_rgb)
            day_top_lab.append(top_lab)
            day_bot_lab.append(bot_lab)

            pr, pg, pb = _rgb01_to_u8(p_rgb_mean)
            photo_records.append(
                {
                    "date": date_str,
                    "filename": path.name,
                    "rgb_r": pr,
                    "rgb_g": pg,
                    "rgb_b": pb,
                    "hsv_h_deg": float(p_hsv_mean[0] * 360.0),
                    "hsv_s": float(p_hsv_mean[1]),
                    "hsv_v": float(p_hsv_mean[2]),
                    "lab_l": float(p_lab_mean[0]),
                    "lab_a": float(p_lab_mean[1]),
                    "lab_b": float(p_lab_mean[2]),
                }
            )

        all_rgb = np.vstack(day_rgb_list)
        all_hsv = np.vstack(day_hsv_list)
        all_lab = np.vstack(day_lab_list)

        # 1. Average RGB
        avg_rgb01 = all_rgb.mean(axis=0)
        avg_r, avg_g, avg_b = _rgb01_to_u8(avg_rgb01)

        # 2. Average HSV + equivalent display RGB
        avg_hsv = all_hsv.mean(axis=0)
        avg_hsv_rgb01 = skcolor.hsv2rgb(avg_hsv.reshape(1, 1, 3)).reshape(3)
        ah_r, ah_g, ah_b = _rgb01_to_u8(avg_hsv_rgb01)

        # 3. k=3 k-Means Dominant Palette (in CIELAB)
        km_palette = _compute_kmeans_palette(all_lab, k=3)

        # 4. Circular Mean Hue + Hue Entropy
        circ_deg, circ_r, hue_ent = _compute_circular_hue_and_entropy(all_hsv)
        circ_display_hsv = np.array([circ_deg / 360.0, max(float(avg_hsv[1]), 0.45), max(float(avg_hsv[2]), 0.55)])
        circ_rgb01 = skcolor.hsv2rgb(circ_display_hsv.reshape(1, 1, 3)).reshape(3)
        ch_r, ch_g, ch_b = _rgb01_to_u8(circ_rgb01)

        # 5. CIELAB mean/std + equivalent display RGB
        lab_mean = all_lab.mean(axis=0)
        lab_std = all_lab.std(axis=0)
        lab_rgb01 = skcolor.lab2rgb(lab_mean.reshape(1, 1, 3)).reshape(3)
        lb_r, lb_g, lb_b = _rgb01_to_u8(lab_rgb01)

        # 6. Per-photo median
        med_rgb01 = np.median(np.vstack(per_photo_rgb), axis=0)
        med_hsv = np.median(np.vstack(per_photo_hsv), axis=0)
        med_lab = np.median(np.vstack(per_photo_lab), axis=0)
        mr, mg, mb = _rgb01_to_u8(med_rgb01)

        # 7. Top-third vs Bottom-third
        top_rgb01 = np.mean(day_top_rgb, axis=0)
        bot_rgb01 = np.mean(day_bot_rgb, axis=0)
        top_lab_m = np.mean(day_top_lab, axis=0)
        bot_lab_m = np.mean(day_bot_lab, axis=0)
        tr, tg, tb = _rgb01_to_u8(top_rgb01)
        br, bg, bb = _rgb01_to_u8(bot_rgb01)

        daily_records.append(
            {
                "date": date_str,
                "photo_count": len(paths),
                # 1. Average RGB
                "avg_rgb_r": avg_r,
                "avg_rgb_g": avg_g,
                "avg_rgb_b": avg_b,
                # 2. Average HSV
                "avg_hsv_h_deg": float(avg_hsv[0] * 360.0),
                "avg_hsv_s": float(avg_hsv[1]),
                "avg_hsv_v": float(avg_hsv[2]),
                "avg_hsv_rgb_r": ah_r,
                "avg_hsv_rgb_g": ah_g,
                "avg_hsv_rgb_b": ah_b,
                # 3. k=3 k-Means
                "km1_r": km_palette[0][0][0],
                "km1_g": km_palette[0][0][1],
                "km1_b": km_palette[0][0][2],
                "km1_pct": km_palette[0][1],
                "km2_r": km_palette[1][0][0],
                "km2_g": km_palette[1][0][1],
                "km2_b": km_palette[1][0][2],
                "km2_pct": km_palette[1][1],
                "km3_r": km_palette[2][0][0],
                "km3_g": km_palette[2][0][1],
                "km3_b": km_palette[2][0][2],
                "km3_pct": km_palette[2][1],
                # 4. Circular Mean Hue + Hue Entropy
                "circ_hue_deg": circ_deg,
                "circ_hue_r": circ_r,
                "hue_entropy": hue_ent,
                "circ_rgb_r": ch_r,
                "circ_rgb_g": ch_g,
                "circ_rgb_b": ch_b,
                # 5. CIELAB
                "lab_l": float(lab_mean[0]),
                "lab_a": float(lab_mean[1]),
                "lab_b": float(lab_mean[2]),
                "lab_l_std": float(lab_std[0]),
                "lab_a_std": float(lab_std[1]),
                "lab_b_std": float(lab_std[2]),
                "lab_rgb_r": lb_r,
                "lab_rgb_g": lb_g,
                "lab_rgb_b": lb_b,
                # 6. Per-photo median
                "med_rgb_r": mr,
                "med_rgb_g": mg,
                "med_rgb_b": mb,
                "med_hsv_h_deg": float(med_hsv[0] * 360.0),
                "med_hsv_s": float(med_hsv[1]),
                "med_hsv_v": float(med_hsv[2]),
                "med_lab_l": float(med_lab[0]),
                "med_lab_a": float(med_lab[1]),
                "med_lab_b": float(med_lab[2]),
                # 7. Top-third vs Bottom-third
                "top_rgb_r": tr,
                "top_rgb_g": tg,
                "top_rgb_b": tb,
                "bot_rgb_r": br,
                "bot_rgb_g": bg,
                "bot_rgb_b": bb,
                "top_lab_l": float(top_lab_m[0]),
                "top_lab_a": float(top_lab_m[1]),
                "top_lab_b": float(top_lab_m[2]),
                "bot_lab_l": float(bot_lab_m[0]),
                "bot_lab_a": float(bot_lab_m[1]),
                "bot_lab_b": float(bot_lab_m[2]),
            }
        )

    photo_df = pd.DataFrame.from_records(photo_records)
    daily_df = pd.DataFrame.from_records(daily_records)
    return photo_df, daily_df
