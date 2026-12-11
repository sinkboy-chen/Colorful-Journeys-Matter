"""Distance-weighted TF-IDF experiments (Exp 1 & Exp 2) using only daily lat/lng."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from src.location_parser import get_daily_average_locations
from src.photo_cache import build_or_load_photo_cache
from src.photo_color_parser import DEFAULT_END_DATE, DEFAULT_START_DATE
from src.tfidf_color_methods import (
    compute_vocab_tf_matrix,
    fit_global_color_vocab,
    plot_111_stripes_grid,
    plot_stacked_strips,
    select_top_vocab_colors,
)


OUTPUT_DIR = Path("outputs")
EARTH_RADIUS_KM = 6371.0


def haversine_distance_matrix(lat_deg: np.ndarray, lng_deg: np.ndarray) -> np.ndarray:
    """Compute pairwise great-circle distance matrix (km) from daily latitude/longitude."""
    lat_rad = np.radians(lat_deg)[:, None]
    lng_rad = np.radians(lng_deg)[:, None]
    d_lat = lat_rad - lat_rad.T
    d_lng = lng_rad - lng_rad.T

    a = np.sin(d_lat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(lat_rad.T) * (np.sin(d_lng / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def compute_distance_weighted_idf(
    dist_km: np.ndarray,
    presence_matrix: np.ndarray,
    active_mask: np.ndarray,
    weight_mode: str = "gaussian",
    scale_km: float = 150.0,
) -> np.ndarray:
    """Compute (D, V) IDF matrix where comparison days are weighted by geographic distance."""
    if weight_mode == "unweighted":
        w = np.ones_like(dist_km, dtype=np.float64)
    elif weight_mode == "gaussian":
        w = 1.0 - np.exp(-(dist_km**2) / (2.0 * (scale_km**2)))
    elif weight_mode == "linear":
        w = np.minimum(1.0, dist_km / scale_km)
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    # Zero out inactive days and each day's self-comparison
    w = w * active_mask[None, :]
    np.fill_diagonal(w, 0.0)

    n_eff = np.sum(w, axis=1, keepdims=True)
    df_dist = w @ presence_matrix
    return np.log((n_eff + 1.0) / (df_dist + 1.0)) + 1.0


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dates, _, images_u8 = build_or_load_photo_cache(
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )
    locations_df = get_daily_average_locations(
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    ).sort_values("date").reset_index(drop=True)

    vocab_df = fit_global_color_vocab(
        dates,
        images_u8,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
        n_colors=64,
    )
    all_days, photo_counts, tf_matrix = compute_vocab_tf_matrix(
        dates,
        images_u8,
        vocab_df,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
        sigma=15.0,
    )

    loc_indexed = locations_df.set_index("date").reindex(all_days)
    dist_km = haversine_distance_matrix(
        loc_indexed["avg_latitude"].to_numpy(dtype=np.float64),
        loc_indexed["avg_longitude"].to_numpy(dtype=np.float64),
    )

    active_mask = photo_counts > 0
    presence_matrix = (tf_matrix >= 0.02).astype(np.float64)

    # Exp 1: Distance-scale sweep vs unweighted baseline (no area labels)
    configs = [
        ("Unweighted", "unweighted", 0.0),
        ("Gaussian L=50 km", "gaussian", 50.0),
        ("Gaussian L=150 km", "gaussian", 150.0),
        ("Gaussian L=400 km", "gaussian", 400.0),
        ("Linear R=300 km", "linear", 300.0),
    ]

    strips: list[tuple[str, pd.DataFrame, str]] = []
    results_by_name: dict[str, pd.DataFrame] = {}

    for label, mode, scale in configs:
        idf_mat = compute_distance_weighted_idf(
            dist_km, presence_matrix, active_mask, weight_mode=mode, scale_km=scale
        )
        top_df = select_top_vocab_colors(
            all_days, photo_counts, tf_matrix, idf_mat, vocab_df, top_k=3
        )
        results_by_name[label] = top_df
        strips.append((label, top_df, "tfidf_rank"))

    plot_stacked_strips(
        strips,
        all_days,
        title="Exp 1: Distance-Weighted IDF Scale Sweep (Lat/Lng Haversine Only)",
        subtitle="Top-1 color per day across Aug 21 – Dec 09 (higher distance weight = nearby days penalized less)",
        output_path=OUTPUT_DIR / "dist_exp1_scale_strip.png",
        trip_spans=None,
    )

    # Exp 2: Full 111-day top-3 grid for L=150 km
    best_df = results_by_name["Gaussian L=150 km"]
    best_df.to_csv(OUTPUT_DIR / "dist_exp2_top3.csv", index=False)
    plot_111_stripes_grid(
        best_df,
        all_days,
        weight_col="tfidf_weight",
        rank_col="tfidf_rank",
        title="Exp 2: Distance-Weighted TF-IDF Top-3 Palette (Gaussian L=150 km)",
        subtitle="IDF weighted by 1 - exp(-d^2 / (2 * 150^2)) from daily lat/lng | label: MM-DD (photo count)",
        output_path=OUTPUT_DIR / "dist_exp2_top3_grid.png",
    )

    # Print brief diff summary against unweighted baseline
    base_top1 = results_by_name["Unweighted"].query("tfidf_rank == 0").set_index("date")["vocab_id"]
    for label, df_res in results_by_name.items():
        if label == "Unweighted":
            continue
        cur_top1 = df_res.query("tfidf_rank == 0").set_index("date")["vocab_id"]
        changed = int((base_top1 != cur_top1).sum())
        print(f"{label}: {changed} / {len(all_days)} days changed Top-1 color vs Unweighted")

    print("Saved: outputs/dist_exp1_scale_strip.png")
    print("Saved: outputs/dist_exp2_top3_grid.png")
    print("Saved: outputs/dist_exp2_top3.csv")


if __name__ == "__main__":
    main()
