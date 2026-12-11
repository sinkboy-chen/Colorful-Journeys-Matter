"""Single-command pipeline to reproduce all data, figures, and statistics for report.tex."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts import daily_location
from scripts.daily_location import DEFAULT_GEOJSON_PATH, draw_country_basemap
from src.location_parser import get_daily_average_locations
from src.photo_cache import build_or_load_photo_cache
from src.photo_color_parser import DEFAULT_END_DATE, DEFAULT_START_DATE
from src.spatial_tfidf import compute_distance_weighted_idf, haversine_distance_matrix
from src.tfidf_color_methods import (
    calendar_dates,
    compute_daily_kmeans_clusters,
    compute_raw_daily_avg_rgb,
    compute_vocab_daily_tfidf,
    compute_vocab_tf_matrix,
    fit_global_color_vocab,
    plot_111_stripes_grid,
    plot_111_top1_grid,
    plot_stacked_strips,
    plot_vocab_idf_spectrum,
    score_clusters_tfidf,
    select_top_vocab_colors,
)


OUTPUT_DIR = Path("outputs")
TRIP_SPANS = [
    ("2026-08-25", "2026-08-28", "Valencia"),
    ("2026-09-07", "2026-09-22", "Camino"),
    ("2026-10-01", "2026-10-07", "Nice / S.FR"),
    ("2026-10-10", "2026-10-17", "Iceland"),
    ("2026-10-28", "2026-11-06", "S. France"),
    ("2026-11-19", "2026-11-26", "Andalusia / Madrid"),
]


def _assign_trip_region(row: pd.Series) -> str:
    """Assign each day to a geographic region solely for post-hoc regional F-ratio evaluation."""
    lat = float(row["avg_latitude"])
    lng = float(row["avg_longitude"])
    if lat > 60.0:
        return "Iceland"
    if lng < -5.2:
        return "Camino"
    if lat > 42.3 and lng > 1.0:
        return "S. France"
    if 41.2 <= lat <= 41.6 and 1.9 <= lng <= 2.4:
        return "Barcelona"
    return "Other Spain"


def evaluate_scorecard(
    methods: list[tuple[str, pd.DataFrame, str]],
    locations_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute inter-day Delta-E, mean chroma, photo-volume bias, and regional F-ratio."""
    loc = locations_df.copy()
    loc["region"] = loc.apply(_assign_trip_region, axis=1)
    regions = loc.set_index("date")["region"]

    rows: list[dict[str, object]] = []
    for name, df_m, rank_col in methods:
        top1 = df_m[df_m[rank_col] == 0].sort_values("date").copy()
        top1["region"] = top1["date"].map(regions)

        labs = top1[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=np.float64)
        diff = labs[:, None, :] - labs[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        triu_idx = np.triu_indices(len(labs), k=1)
        mean_pairwise_de = float(np.mean(dist[triu_idx]))

        chroma = np.hypot(labs[:, 1], labs[:, 2])
        mean_chroma = float(np.mean(chroma))

        rho, p_val = spearmanr(top1["photo_count"].to_numpy(), chroma)

        grand_mean = labs.mean(axis=0)
        ss_between = 0.0
        ss_within = 0.0
        n_groups = 0
        for _, grp in top1.groupby("region"):
            g_labs = grp[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=np.float64)
            if len(g_labs) == 0:
                continue
            n_groups += 1
            g_mean = g_labs.mean(axis=0)
            ss_between += len(g_labs) * float(np.sum((g_mean - grand_mean) ** 2))
            ss_within += float(np.sum((g_labs - g_mean) ** 2))

        f_ratio = (ss_between / max(n_groups - 1, 1)) / (ss_within / max(len(labs) - n_groups, 1))
        rows.append(
            {
                "method": name,
                "mean_pairwise_delta_e": mean_pairwise_de,
                "mean_chroma": mean_chroma,
                "abs_volume_spearman_r": float(abs(rho)),
                "volume_spearman_p": float(p_val),
                "regional_f_ratio": float(f_ratio),
            }
        )
    return pd.DataFrame.from_records(rows)


def plot_report_maps(
    locations_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Render 3-panel Natural Earth map comparing Avg RGB, Temporal W=7, and Spatial L=400 km."""
    panels_spec = [
        ("(a) Daily Average RGB", raw_df, "tfidf_rank"),
        ("(b) Temporal TF-IDF (V=64, W=7)", temporal_df, "tfidf_rank"),
        ("(c) Spatial TF-IDF (V=64, L=400 km)", spatial_df, "tfidf_rank"),
    ]

    lng_min, lng_max = locations_df["avg_longitude"].min(), locations_df["avg_longitude"].max()
    lat_min, lat_max = locations_df["avg_latitude"].min(), locations_df["avg_latitude"].max()
    xlim = (lng_min - max(2.5, (lng_max - lng_min) * 0.1), lng_max + max(2.5, (lng_max - lng_min) * 0.1))
    ylim = (lat_min - max(2.0, (lat_max - lat_min) * 0.08), lat_max + max(2.0, (lat_max - lat_min) * 0.08))
    mean_lat = 0.5 * (ylim[0] + ylim[1])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), constrained_layout=True)

    for idx, (ax, (title, df_src, rank_col)) in enumerate(zip(axes, panels_spec)):
        top1 = df_src[df_src[rank_col] == 0][["date", "rgb_r", "rgb_g", "rgb_b"]]
        merged = locations_df.merge(top1, on="date").sort_values("date")

        draw_country_basemap(ax, DEFAULT_GEOJSON_PATH, xlim=xlim, ylim=ylim)
        ax.plot(
            merged["avg_longitude"],
            merged["avg_latitude"],
            color="#475569",
            linewidth=0.85,
            alpha=0.45,
            zorder=2,
        )
        colors = merged[["rgb_r", "rgb_g", "rgb_b"]].to_numpy(dtype=float) / 255.0
        ax.scatter(
            merged["avg_longitude"],
            merged["avg_latitude"],
            c=colors,
            s=232,
            edgecolors="#0f172a",
            linewidths=0.6,
            alpha=0.96,
            zorder=3,
        )
        ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("Longitude (°E)", fontsize=9.5)
        if idx == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=9.5)
        ax.grid(True, linestyle="--", color="#cbd5e1", alpha=0.45, zorder=0)

    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def print_regional_summary(
    locations_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    vocab_w7: pd.DataFrame,
    spatial_l400: pd.DataFrame,
) -> None:
    """Print exact per-region summary statistics for writing the report narrative."""
    loc = locations_df.copy()
    loc["region"] = loc.apply(_assign_trip_region, axis=1)

    for name, df_src in [("Avg RGB", raw_df), ("Vocab W=7", vocab_w7), ("Spatial L=400km", spatial_l400)]:
        top1 = df_src[df_src["tfidf_rank"] == 0].merge(loc[["date", "region", "avg_latitude", "avg_longitude"]], on="date")
        print(f"\n--- Regional Mean CIELAB & RGB: {name} ---")
        summary = (
            top1.groupby("region")
            .agg(
                days=("date", "count"),
                photos=("photo_count", "sum"),
                lab_l=("lab_l", "mean"),
                lab_a=("lab_a", "mean"),
                lab_b=("lab_b", "mean"),
                rgb_r=("rgb_r", "mean"),
                rgb_g=("rgb_g", "mean"),
                rgb_b=("rgb_b", "mean"),
            )
            .reset_index()
        )
        print(summary.to_string(index=False))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Location parsing & validation map (reusing daily_location.py)
    daily_location.main()
    locations_df = get_daily_average_locations(
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    ).sort_values("date").reset_index(drop=True)

    # 2. Load cached 3,379 EXIF-oriented photos
    dates, _, images_u8 = build_or_load_photo_cache(
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )
    all_dates = calendar_dates(DEFAULT_START_DATE, DEFAULT_END_DATE)

    # 3. Avg RGB & Raw k=3 k-Means
    raw_avg_df = compute_raw_daily_avg_rgb(dates, images_u8, DEFAULT_START_DATE, DEFAULT_END_DATE)
    raw_avg_df.to_csv(OUTPUT_DIR / "report_avg_rgb.csv", index=False)
    plot_111_top1_grid(
        raw_avg_df,
        all_dates,
        rank_col="tfidf_rank",
        title="Daily Average RGB (3,379 Photos, 111 Days)",
        subtitle=f"{DEFAULT_START_DATE} to {DEFAULT_END_DATE} | Single-pixel daily mean | label: MM-DD (photo count)",
        output_path=OUTPUT_DIR / "report_avg_rgb_grid.png",
        badge_col=None,
    )

    clusters_df = compute_daily_kmeans_clusters(
        dates, images_u8, DEFAULT_START_DATE, DEFAULT_END_DATE, k=3
    )
    clusters_df.to_csv(OUTPUT_DIR / "exp0_daily_kmeans3.csv", index=False)
    plot_111_stripes_grid(
        clusters_df,
        all_dates,
        weight_col="share",
        rank_col="cluster_rank",
        title=f"Baseline k=3 k-Means Palette ({len(images_u8):,} photos, 111 days)",
        subtitle=f"{DEFAULT_START_DATE} to {DEFAULT_END_DATE} | Raw pixel-share stripes | label: MM-DD (photo count)",
        output_path=OUTPUT_DIR / "exp0_baseline_kmeans3.png",
    )

    # 4. Global V=64 Vocabulary + Temporal Window Experiments (Exp 3 & Exp 4)
    vocab_df = fit_global_color_vocab(
        dates, images_u8, DEFAULT_START_DATE, DEFAULT_END_DATE, n_colors=64, samples_per_day=800
    )
    vocab_stats_w0, vocab_w0 = compute_vocab_daily_tfidf(
        dates, images_u8, vocab_df, DEFAULT_START_DATE, DEFAULT_END_DATE, sigma=15.0, top_k=3, window_exclude=0
    )
    _, vocab_w7 = compute_vocab_daily_tfidf(
        dates, images_u8, vocab_df, DEFAULT_START_DATE, DEFAULT_END_DATE, sigma=15.0, top_k=3, window_exclude=7
    )
    vocab_stats_w0.to_csv(OUTPUT_DIR / "exp3_vocab_64.csv", index=False)
    vocab_w7.to_csv(OUTPUT_DIR / "report_vocab_w7_top3.csv", index=False)
    plot_vocab_idf_spectrum(vocab_stats_w0, OUTPUT_DIR / "exp3_vocab_idf_spectrum.png")

    k3_sqrt_w0 = score_clusters_tfidf(clusters_df, tf_mode="sqrt", sigma=15.0, window_exclude=0)
    k3_sqrt_w7 = score_clusters_tfidf(clusters_df, tf_mode="sqrt", sigma=15.0, window_exclude=7)
    plot_stacked_strips(
        [
            ("k=3 sqrt(p), W=0", k3_sqrt_w0, "tfidf_rank"),
            ("k=3 sqrt(p), W=7", k3_sqrt_w7, "tfidf_rank"),
            ("Vocab V=64, W=0", vocab_w0, "tfidf_rank"),
            ("Vocab V=64, W=7", vocab_w7, "tfidf_rank"),
        ],
        all_dates,
        title="Exp 4: Global IDF (W=0) vs. 7-Day Temporal Exclusion Window (W=7)",
        subtitle="Does excluding +/-7 days prevent multi-day trips (Iceland, Camino) from penalizing themselves?",
        output_path=OUTPUT_DIR / "exp4_window_comparison.png",
        trip_spans=TRIP_SPANS,
    )

    # 5. Spatial Distance-Weighted TF-IDF Experiments (L=50, 150, 400 km, Linear R=300 km)
    all_days, photo_counts, tf_matrix = compute_vocab_tf_matrix(
        dates, images_u8, vocab_df, DEFAULT_START_DATE, DEFAULT_END_DATE, sigma=15.0
    )
    loc_indexed = locations_df.set_index("date").reindex(all_days)
    dist_km = haversine_distance_matrix(
        loc_indexed["avg_latitude"].to_numpy(dtype=np.float64),
        loc_indexed["avg_longitude"].to_numpy(dtype=np.float64),
    )
    active_mask = photo_counts > 0
    presence_matrix = (tf_matrix >= 0.02).astype(np.float64)

    spatial_results: dict[str, pd.DataFrame] = {}
    for label, mode, scale in [
        ("Unweighted", "unweighted", 0.0),
        ("Gaussian L=50 km", "gaussian", 50.0),
        ("Gaussian L=150 km", "gaussian", 150.0),
        ("Gaussian L=400 km", "gaussian", 400.0),
        ("Linear R=300 km", "linear", 300.0),
    ]:
        idf_mat = compute_distance_weighted_idf(
            dist_km, presence_matrix, active_mask, weight_mode=mode, scale_km=scale
        )
        spatial_results[label] = select_top_vocab_colors(
            all_days, photo_counts, tf_matrix, idf_mat, vocab_df, top_k=3
        )

    spatial_l400 = spatial_results["Gaussian L=400 km"]
    spatial_l400.to_csv(OUTPUT_DIR / "report_spatial_l400_top3.csv", index=False)

    plot_stacked_strips(
        [(lbl, df_r, "tfidf_rank") for lbl, df_r in spatial_results.items()],
        all_dates,
        title="Exp 1: Distance-Weighted IDF Scale Sweep (Lat/Lng Haversine Only)",
        subtitle="Top-1 color per day across Aug 21 – Dec 09 (higher distance weight = nearby days penalized less)",
        output_path=OUTPUT_DIR / "dist_exp1_scale_strip.png",
        trip_spans=None,
    )

    # 6. Unified Report Figures & Table (strictly 2 figures + 1 table for the 3-page report)
    plot_stacked_strips(
        [
            ("Daily Avg RGB", raw_avg_df, "tfidf_rank"),
            ("Raw k=3 Top-1", clusters_df, "cluster_rank"),
            ("Vocab V=64 (W=0)", vocab_w0, "tfidf_rank"),
            ("Temporal TF-IDF (W=7)", vocab_w7, "tfidf_rank"),
            ("Spatial TF-IDF (L=400km)", spatial_l400, "tfidf_rank"),
        ],
        all_dates,
        title="Chronological Progression: From Raw Average RGB to Temporal & Spatial TF-IDF",
        subtitle="Top-1 daily color across 111 exchange days (Aug 21 – Dec 09, 2026; 3,379 photos)",
        output_path=OUTPUT_DIR / "report_fig1_progression_strip.png",
        trip_spans=TRIP_SPANS,
    )

    plot_report_maps(
        locations_df,
        raw_avg_df,
        vocab_w7,
        spatial_l400,
        OUTPUT_DIR / "report_fig2_geographic_maps.png",
    )

    scorecard_df = evaluate_scorecard(
        [
            ("Daily Avg RGB", raw_avg_df, "tfidf_rank"),
            ("Raw k=3 Top-1", clusters_df, "cluster_rank"),
            ("Vocab V=64 (W=0)", vocab_w0, "tfidf_rank"),
            ("Temporal TF-IDF (V=64, W=7)", vocab_w7, "tfidf_rank"),
            ("Spatial TF-IDF (V=64, L=400km)", spatial_l400, "tfidf_rank"),
        ],
        locations_df,
    )
    scorecard_df.to_csv(OUTPUT_DIR / "report_table1_scorecard.csv", index=False)

    print("\n=== Dataset Summary ===")
    print(f"Days: {len(all_dates)} | Photos: {len(images_u8)} | Timeline points: {int(locations_df['point_count'].sum())}")
    print(
        f"Photos/day: min={int(raw_avg_df['photo_count'].min())}, "
        f"median={float(raw_avg_df['photo_count'].median()):.1f}, "
        f"mean={float(raw_avg_df['photo_count'].mean()):.1f}, "
        f"max={int(raw_avg_df['photo_count'].max())}"
    )
    print(
        f"Stop-color vocab DF range (out of 111): min={int(vocab_stats_w0['df_days'].min())}, "
        f"max={int(vocab_stats_w0['df_days'].max())}, "
        f"colors with DF>=50: {int((vocab_stats_w0['df_days'] >= 50).sum())}/64"
    )
    print("\n=== Report Table 1: Method Scorecard ===")
    print(scorecard_df.to_string(index=False))
    print_regional_summary(locations_df, raw_avg_df, vocab_w7, spatial_l400)


if __name__ == "__main__":
    main()
