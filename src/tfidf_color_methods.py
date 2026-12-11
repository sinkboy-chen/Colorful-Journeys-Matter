"""Mathematical methods and visualization helpers for k-Means + TF-IDF color analysis."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


GRID_COLS = 16
GRID_ROWS = 7


def calendar_dates(start_date: str, end_date: str) -> list[str]:
    """Return inclusive chronological list of ISO date strings."""
    cur = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    out: list[str] = []
    while cur <= end:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def rgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB array (..., 3) to float32 CIELAB (L in [0,100], a,b in ~[-128,127])."""
    rgb_f32 = rgb_u8.astype(np.float32) / 255.0
    shape = rgb_f32.shape
    lab = cv2.cvtColor(rgb_f32.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
    return lab.reshape(shape)


def lab_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    """Convert float32 CIELAB array (..., 3) back to uint8 RGB (..., 3)."""
    lab_f32 = np.asarray(lab, dtype=np.float32)
    shape = lab_f32.shape
    rgb = cv2.cvtColor(lab_f32.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB)
    rgb = np.clip(rgb, 0.0, 1.0).reshape(shape)
    return np.rint(rgb * 255.0).astype(np.uint8)


def _sample_day_pixels(day_images_u8: np.ndarray, max_pixels: int) -> np.ndarray:
    """Flatten day images (N, H, W, 3) and uniformly subsample up to max_pixels."""
    flat = day_images_u8.reshape(-1, 3)
    if len(flat) <= max_pixels:
        return flat
    idx = np.linspace(0, len(flat) - 1, max_pixels, dtype=int)
    return flat[idx]


def compute_daily_kmeans_clusters(
    dates: np.ndarray,
    images_u8: np.ndarray,
    start_date: str,
    end_date: str,
    k: int = 3,
    max_pixels_per_day: int = 25_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit k=3 CIELAB k-Means per day and return long-form DataFrame (1 row per cluster)."""
    all_days = calendar_dates(start_date, end_date)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    records: list[dict[str, object]] = []

    for d_idx, day_str in enumerate(all_days):
        mask = dates == day_str
        photo_count = int(np.sum(mask))
        if photo_count == 0:
            continue

        sample_rgb = _sample_day_pixels(images_u8[mask], max_pixels_per_day)
        sample_lab = rgb_u8_to_lab(sample_rgb)

        cv2.setRNGSeed(seed)
        _, labels, centers = cv2.kmeans(
            np.ascontiguousarray(sample_lab, dtype=np.float32),
            k,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )
        flat_labels = labels.ravel()
        counts = np.bincount(flat_labels, minlength=k)
        shares = counts / float(len(flat_labels))
        centers_rgb = lab_to_rgb_u8(centers)

        order = np.argsort(-shares)
        for rank, c_id in enumerate(order):
            l_val, a_val, b_val = centers[c_id]
            r_val, g_val, bl_val = centers_rgb[c_id]
            chroma = float(np.hypot(a_val, b_val))
            records.append(
                {
                    "day_idx": d_idx,
                    "date": day_str,
                    "photo_count": photo_count,
                    "cluster_rank": rank,
                    "lab_l": float(l_val),
                    "lab_a": float(a_val),
                    "lab_b": float(b_val),
                    "rgb_r": int(r_val),
                    "rgb_g": int(g_val),
                    "rgb_b": int(bl_val),
                    "share": float(shares[c_id]),
                    "chroma": chroma,
                }
            )

    return pd.DataFrame.from_records(records)


def score_clusters_tfidf(
    clusters_df: pd.DataFrame,
    tf_mode: str = "linear",
    sigma: float = 15.0,
    alpha_chroma: float = 0.0,
    window_exclude: int = 0,
) -> pd.DataFrame:
    """Compute continuous TF-IDF scores for each day's k-Means clusters.

    Args:
        clusters_df: Output from compute_daily_kmeans_clusters.
        tf_mode: 'linear' (p), 'sqrt' (sqrt(p)), or 'log' (log(1 + 100*p)).
        sigma: Gaussian kernel bandwidth in CIELAB Delta-E units.
        alpha_chroma: Optional chroma multiplier (1 + alpha * chroma / 100).
        window_exclude: Exclude days within +/- window_exclude when computing DF (0 = global).
    """
    df = clusters_df.copy()
    days = sorted(df["date"].unique())
    n_days = len(days)

    day_to_pos = {d: i for i, d in enumerate(days)}
    labs = df[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=np.float32)
    day_pos = df["day_idx"].to_numpy() if "day_idx" in df.columns else df["date"].map(day_to_pos).to_numpy()

    # Pairwise squared Euclidean distance in CIELAB between all cluster centroids
    diff = labs[:, None, :] - labs[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    sim = np.exp(-dist2 / (2.0 * (sigma**2)))

    # Group max similarity per target day d'
    unique_day_ids = np.unique(day_pos)
    df_vals = np.zeros(len(df), dtype=np.float64)
    for target_d in unique_day_ids:
        target_mask = day_pos == target_d
        max_sim_to_target = np.max(sim[:, target_mask], axis=1)
        if window_exclude > 0:
            keep_mask = np.abs(day_pos - target_d) > window_exclude
            df_vals += np.where(keep_mask, max_sim_to_target, 0.0)
        else:
            df_vals += max_sim_to_target

    if window_exclude > 0:
        # Adjust effective corpus size per day
        eff_docs = np.array(
            [np.sum(np.abs(unique_day_ids - d) > window_exclude) for d in day_pos],
            dtype=np.float64,
        )
    else:
        eff_docs = np.full(len(df), float(n_days), dtype=np.float64)

    shares = df["share"].to_numpy(dtype=np.float64)
    if tf_mode == "linear":
        tf = shares
    elif tf_mode == "sqrt":
        tf = np.sqrt(shares)
    elif tf_mode == "log":
        tf = np.log1p(100.0 * shares)
    else:
        raise ValueError(f"Unknown tf_mode: {tf_mode}")

    idf = np.log((eff_docs + 1.0) / (df_vals + 1.0)) + 1.0
    chroma_factor = 1.0 + alpha_chroma * (df["chroma"].to_numpy(dtype=np.float64) / 100.0)
    score = tf * idf * chroma_factor

    df["tf"] = tf
    df["df_continuous"] = df_vals
    df["idf"] = idf
    df["tfidf_score"] = score

    day_totals = df.groupby("date")["tfidf_score"].transform("sum")
    df["tfidf_weight"] = df["tfidf_score"] / day_totals.clip(lower=1e-12)
    df["tfidf_rank"] = (
        df.groupby("date")["tfidf_score"].rank(ascending=False, method="first").astype(int) - 1
    )
    return df


def fit_global_color_vocab(
    dates: np.ndarray,
    images_u8: np.ndarray,
    start_date: str,
    end_date: str,
    n_colors: int = 64,
    samples_per_day: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Learn a shared CIELAB codebook across equally sampled days."""
    all_days = calendar_dates(start_date, end_date)
    sampled_chunks: list[np.ndarray] = []

    for day_str in all_days:
        mask = dates == day_str
        if not np.any(mask):
            continue
        sampled_rgb = _sample_day_pixels(images_u8[mask], samples_per_day)
        sampled_chunks.append(rgb_u8_to_lab(sampled_rgb))

    all_samples = np.vstack(sampled_chunks)
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(
        np.ascontiguousarray(all_samples, dtype=np.float32),
        n_colors,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    centers_rgb = lab_to_rgb_u8(centers)

    records = []
    for vid in range(n_colors):
        l_val, a_val, b_val = centers[vid]
        r_val, g_val, bl_val = centers_rgb[vid]
        records.append(
            {
                "vocab_id": vid,
                "lab_l": float(l_val),
                "lab_a": float(a_val),
                "lab_b": float(b_val),
                "rgb_r": int(r_val),
                "rgb_g": int(g_val),
                "rgb_b": int(bl_val),
                "chroma": float(np.hypot(a_val, b_val)),
            }
        )
    return pd.DataFrame.from_records(records)


def compute_vocab_tf_matrix(
    dates: np.ndarray,
    images_u8: np.ndarray,
    vocab_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    sigma: float = 15.0,
    max_pixels_per_day: int = 15_000,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute per-day soft-assignment TF matrix (D, V) and photo counts across all calendar days."""
    all_days = calendar_dates(start_date, end_date)
    vocab_lab = vocab_df[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=np.float32)
    tf_matrix = np.zeros((len(all_days), len(vocab_lab)), dtype=np.float64)
    photo_counts = np.zeros(len(all_days), dtype=int)

    for d_idx, day_str in enumerate(all_days):
        mask = dates == day_str
        photo_counts[d_idx] = int(np.sum(mask))
        if photo_counts[d_idx] == 0:
            continue

        sample_rgb = _sample_day_pixels(images_u8[mask], max_pixels_per_day)
        sample_lab = rgb_u8_to_lab(sample_rgb)

        diff = sample_lab[:, None, :] - vocab_lab[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        weights = np.exp(-dist2 / (2.0 * (sigma**2)))
        weights_sum = np.sum(weights, axis=1, keepdims=True)
        soft_assign = np.divide(weights, np.maximum(weights_sum, 1e-12))
        tf_matrix[d_idx] = soft_assign.mean(axis=0)

    return all_days, photo_counts, tf_matrix


def select_top_vocab_colors(
    all_days: list[str],
    photo_counts: np.ndarray,
    tf_matrix: np.ndarray,
    idf_matrix: np.ndarray,
    vocab_df: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    """Select top_k vocabulary colors per day given (D, V) TF and (D, V) IDF matrices."""
    daily_records: list[dict[str, object]] = []
    for d_idx, day_str in enumerate(all_days):
        if photo_counts[d_idx] == 0:
            continue

        idf_vec = idf_matrix[d_idx]
        scores = tf_matrix[d_idx] * idf_vec
        top_ids = np.argsort(-scores)[:top_k]
        score_sum = float(np.sum(scores[top_ids])) or 1.0

        for rank, vid in enumerate(top_ids):
            vrow = vocab_df.iloc[int(vid)]
            daily_records.append(
                {
                    "date": day_str,
                    "photo_count": int(photo_counts[d_idx]),
                    "tfidf_rank": rank,
                    "vocab_id": int(vid),
                    "rgb_r": int(vrow["rgb_r"]),
                    "rgb_g": int(vrow["rgb_g"]),
                    "rgb_b": int(vrow["rgb_b"]),
                    "lab_l": float(vrow["lab_l"]),
                    "lab_a": float(vrow["lab_a"]),
                    "lab_b": float(vrow["lab_b"]),
                    "tf": float(tf_matrix[d_idx, vid]),
                    "idf": float(idf_vec[vid]),
                    "tfidf_score": float(scores[vid]),
                    "tfidf_weight": float(scores[vid] / score_sum),
                }
            )
    return pd.DataFrame.from_records(daily_records)


def compute_vocab_daily_tfidf(
    dates: np.ndarray,
    images_u8: np.ndarray,
    vocab_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    sigma: float = 15.0,
    max_pixels_per_day: int = 15_000,
    top_k: int = 3,
    window_exclude: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute soft-assignment TF-IDF over the global color vocabulary.

    Args:
        window_exclude: If > 0, exclude days within +/- window_exclude when computing DF/IDF.

    Returns:
        (vocab_stats_df, daily_top_df)
    """
    all_days, photo_counts, tf_matrix = compute_vocab_tf_matrix(
        dates,
        images_u8,
        vocab_df,
        start_date=start_date,
        end_date=end_date,
        sigma=sigma,
        max_pixels_per_day=max_pixels_per_day,
    )

    active_mask = photo_counts > 0
    n_active_days = int(np.sum(active_mask))
    df_soft = np.sum(tf_matrix[active_mask], axis=0)
    presence_matrix = (tf_matrix >= 0.02).astype(np.float64)
    df_presence = np.sum(presence_matrix[active_mask], axis=0)
    global_idf = np.log((n_active_days + 1.0) / (df_presence + 1.0)) + 1.0

    vocab_stats = vocab_df.copy()
    vocab_stats["corpus_tf_sum"] = df_soft
    vocab_stats["df_days"] = df_presence
    vocab_stats["idf"] = global_idf
    vocab_stats = vocab_stats.sort_values("idf", ascending=True).reset_index(drop=True)

    day_indices = np.arange(len(all_days))
    idf_matrix = np.zeros_like(tf_matrix)
    for d_idx in range(len(all_days)):
        if not active_mask[d_idx]:
            continue
        if window_exclude > 0:
            other_mask = active_mask & (np.abs(day_indices - d_idx) > window_exclude)
            n_eff = int(np.sum(other_mask))
            df_local = np.sum(presence_matrix[other_mask], axis=0)
            idf_matrix[d_idx] = np.log((n_eff + 1.0) / (df_local + 1.0)) + 1.0
        else:
            idf_matrix[d_idx] = global_idf

    daily_top_df = select_top_vocab_colors(
        all_days, photo_counts, tf_matrix, idf_matrix, vocab_df, top_k=top_k
    )
    return vocab_stats, daily_top_df


def _rgb_tuple(row: pd.Series) -> tuple[float, float, float]:
    return (float(row["rgb_r"]) / 255.0, float(row["rgb_g"]) / 255.0, float(row["rgb_b"]) / 255.0)


def plot_111_stripes_grid(
    scored_df: pd.DataFrame,
    all_dates: list[str],
    weight_col: str,
    rank_col: str,
    title: str,
    subtitle: str,
    output_path: Path,
) -> Path:
    """Render 111 squares in 16x7 grid where each square has weighted horizontal color stripes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped = {d: g.sort_values(rank_col) for d, g in scored_df.groupby("date")}

    size, x_step, y_step = 1.0, 1.18, 1.38
    fig, ax = plt.subplots(figsize=(GRID_COLS * 0.95, GRID_ROWS * 1.12 + 0.9), constrained_layout=True)

    for idx, day_str in enumerate(all_dates):
        col = idx % GRID_COLS
        grid_row = idx // GRID_COLS
        x = col * x_step
        y = (GRID_ROWS - 1 - grid_row) * y_step

        sub = grouped.get(day_str)
        if sub is None or sub.empty:
            ax.add_patch(
                Rectangle((x, y), size, size, facecolor="#f8fafc", edgecolor="#cbd5e1", linestyle="--", linewidth=0.9)
            )
            count = 0
        else:
            count = int(sub["photo_count"].iloc[0])
            weights = sub[weight_col].to_numpy(dtype=float)
            total = float(np.sum(weights)) or 1.0
            cur_top = y + size
            for (_, row), w in zip(sub.iterrows(), weights):
                h = size * (w / total)
                cur_top -= h
                ax.add_patch(Rectangle((x, cur_top), size, h, facecolor=_rgb_tuple(row), edgecolor="none", zorder=2))
            ax.add_patch(Rectangle((x, y), size, size, facecolor="none", edgecolor="#334155", linewidth=0.55, zorder=3))

        label = f"{day_str[5:]} ({count})" if count > 0 else day_str[5:]
        ax.text(x + size / 2.0, y - 0.14, label, ha="center", va="top", fontsize=6.5, color="#334155")

    ax.set_xlim(-0.2, (GRID_COLS - 1) * x_step + size + 0.2)
    ax.set_ylim(-0.42, (GRID_ROWS - 1) * y_step + size + 0.25)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    ax.set_title(subtitle, fontsize=9.5, color="#475569", pad=6)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_111_top1_grid(
    scored_df: pd.DataFrame,
    all_dates: list[str],
    rank_col: str,
    title: str,
    subtitle: str,
    output_path: Path,
    badge_col: str | None = "tfidf_score",
) -> Path:
    """Render 111 squares in 16x7 grid showing the single highest-ranked color per day."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top1 = scored_df[scored_df[rank_col] == 0].set_index("date")

    size, x_step, y_step = 1.0, 1.18, 1.38
    fig, ax = plt.subplots(figsize=(GRID_COLS * 0.95, GRID_ROWS * 1.12 + 0.9), constrained_layout=True)

    for idx, day_str in enumerate(all_dates):
        col = idx % GRID_COLS
        grid_row = idx // GRID_COLS
        x = col * x_step
        y = (GRID_ROWS - 1 - grid_row) * y_step

        if day_str not in top1.index:
            ax.add_patch(
                Rectangle((x, y), size, size, facecolor="#f8fafc", edgecolor="#cbd5e1", linestyle="--", linewidth=0.9)
            )
            count = 0
        else:
            row = top1.loc[day_str]
            rgb = _rgb_tuple(row)
            count = int(row["photo_count"])
            ax.add_patch(Rectangle((x, y), size, size, facecolor=rgb, edgecolor="#334155", linewidth=0.55, zorder=2))
            if badge_col and badge_col in row.index:
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                tcol = "#0f172a" if lum > 0.55 else "#f8fafc"
                ax.text(
                    x + size / 2.0,
                    y + 0.14 * size,
                    f"{float(row[badge_col]):.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    fontweight="semibold",
                    color=tcol,
                    zorder=3,
                )

        label = f"{day_str[5:]} ({count})" if count > 0 else day_str[5:]
        ax.text(x + size / 2.0, y - 0.14, label, ha="center", va="top", fontsize=6.5, color="#334155")

    ax.set_xlim(-0.2, (GRID_COLS - 1) * x_step + size + 0.2)
    ax.set_ylim(-0.42, (GRID_ROWS - 1) * y_step + size + 0.25)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    ax.set_title(subtitle, fontsize=9.5, color="#475569", pad=6)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_stacked_strips(
    strips: list[tuple[str, pd.DataFrame, str]],
    all_dates: list[str],
    title: str,
    subtitle: str,
    output_path: Path,
    trip_spans: list[tuple[str, str, str]] | None = None,
) -> Path:
    """Plot multiple 111-day horizontal color barcode strips stacked vertically for comparison."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_strips = len(strips)
    n_days = len(all_dates)
    date_to_x = {d: i for i, d in enumerate(all_dates)}

    fig, ax = plt.subplots(figsize=(16, 1.35 * n_strips + 1.8), constrained_layout=True)

    for s_idx, (label, df_strip, rank_col) in enumerate(strips):
        y_base = (n_strips - 1 - s_idx) * 1.45
        top1 = df_strip[df_strip[rank_col] == 0].set_index("date")
        for x_i, day_str in enumerate(all_dates):
            if day_str in top1.index:
                rgb = _rgb_tuple(top1.loc[day_str])
            else:
                rgb = (0.95, 0.96, 0.98)
            ax.add_patch(Rectangle((x_i, y_base), 0.94, 0.95, facecolor=rgb, edgecolor="#e2e8f0", linewidth=0.25))
        ax.text(-1.2, y_base + 0.47, label, ha="right", va="center", fontsize=9.5, fontweight="bold", color="#1e293b")

    if trip_spans:
        y_top = (n_strips - 1) * 1.45 + 1.12
        for start_d, end_d, trip_name in trip_spans:
            if start_d not in date_to_x or end_d not in date_to_x:
                continue
            x0 = date_to_x[start_d]
            x1 = date_to_x[end_d] + 0.94
            ax.plot([x0, x1], [y_top, y_top], color="#334155", linewidth=1.6)
            ax.text((x0 + x1) / 2.0, y_top + 0.09, trip_name, ha="center", va="bottom", fontsize=8, fontweight="semibold")

    tick_idx = list(range(0, n_days, 10))
    if (n_days - 1) not in tick_idx:
        tick_idx.append(n_days - 1)
    ax.set_xticks([i + 0.47 for i in tick_idx])
    ax.set_xticklabels([all_dates[i][5:] for i in tick_idx], fontsize=8.5, color="#334155")
    ax.set_yticks([])
    ax.set_xlim(-0.5, n_days + 0.5)
    y_upper = (n_strips - 1) * 1.45 + (1.55 if trip_spans else 1.15)
    ax.set_ylim(-0.2, y_upper)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    ax.set_title(subtitle, fontsize=9.5, color="#475569", pad=8)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_vocab_idf_spectrum(vocab_stats_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot global 64-color codebook sorted from lowest IDF (stop-colors) to highest IDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = vocab_stats_df.sort_values("idf", ascending=True).reset_index(drop=True)
    n_v = len(ordered)

    fig, (ax_sw, ax_bar) = plt.subplots(
        2, 1, figsize=(15, 5.2), gridspec_kw={"height_ratios": [1.0, 1.4]}, sharex=True, constrained_layout=True
    )

    for i, row in ordered.iterrows():
        rgb = _rgb_tuple(row)
        ax_sw.add_patch(Rectangle((i, 0), 0.92, 1.0, facecolor=rgb, edgecolor="#475569", linewidth=0.35))

    ax_sw.set_ylim(0, 1.05)
    ax_sw.set_yticks([])
    ax_sw.set_title(
        f"Global {n_v}-Color Vocabulary Sorted by IDF: Common 'Stop-Colors' (Left) vs. Rare Signature Colors (Right)",
        fontsize=12,
        fontweight="bold",
        pad=8,
    )
    ax_sw.text(0.0, 1.08, "← Lowest IDF (everyday greys / walls / shadows)", fontsize=8.5, color="#475569")
    ax_sw.text(n_v - 0.1, 1.08, "Highest IDF (rare trip colors) →", ha="right", fontsize=8.5, color="#475569")
    for spine in ("top", "right", "left", "bottom"):
        ax_sw.spines[spine].set_visible(False)

    x_pos = np.arange(n_v) + 0.46
    colors = [_rgb_tuple(row) for _, row in ordered.iterrows()]
    ax_bar.bar(x_pos, ordered["df_days"], width=0.82, color=colors, edgecolor="#334155", linewidth=0.35)
    ax_bar.set_ylabel("Days Present (DF, out of 111)")
    ax_bar.set_xlabel("Vocabulary Color Rank (ordered by ascending IDF)")
    ax_bar.set_xlim(-0.3, n_v + 0.1)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

    ax_idf = ax_bar.twinx()
    ax_idf.plot(x_pos, ordered["idf"], color="#0f172a", linewidth=1.6, marker="o", markersize=2.5, label="IDF")
    ax_idf.set_ylabel("IDF Weight")

    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def compute_raw_daily_avg_rgb(
    dates: np.ndarray,
    images_u8: np.ndarray,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Compute baseline 1-pixel daily average RGB (and CIELAB) across cached photos."""
    all_days = calendar_dates(start_date, end_date)
    records: list[dict[str, object]] = []
    for day_str in all_days:
        mask = dates == day_str
        photo_count = int(np.sum(mask))
        if photo_count == 0:
            continue
        mean_rgb = images_u8[mask].reshape(-1, 3).mean(axis=0)
        rgb_u8 = np.rint(np.clip(mean_rgb, 0.0, 255.0)).astype(np.uint8)
        lab = rgb_u8_to_lab(rgb_u8.reshape(1, 3))[0]
        records.append(
            {
                "date": day_str,
                "photo_count": photo_count,
                "tfidf_rank": 0,
                "rgb_r": int(rgb_u8[0]),
                "rgb_g": int(rgb_u8[1]),
                "rgb_b": int(rgb_u8[2]),
                "lab_l": float(lab[0]),
                "lab_a": float(lab[1]),
                "lab_b": float(lab[2]),
                "chroma": float(np.hypot(lab[1], lab[2])),
            }
        )
    return pd.DataFrame.from_records(records)


def compute_photo_level_kmeans_tfidf(
    dates: np.ndarray,
    images_u8: np.ndarray,
    vocab_stats_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    k: int = 3,
    sigma: float = 15.0,
    min_cluster_share: float = 0.12,
    min_delta_e: float = 20.0,
    top_k: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit k=3 k-Means per photo, score clusters via global vocabulary IDF, and pick distinct top-k per day."""
    all_days = calendar_dates(start_date, end_date)
    vocab_lab = vocab_stats_df[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=np.float32)
    vocab_idf = vocab_stats_df["idf"].to_numpy(dtype=np.float64)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)

    # Stride by 2 -> 48x48 = 2,304 pixels per photo for fast per-photo clustering
    sub_images = images_u8[:, ::2, ::2, :]

    per_day_clusters: dict[str, list[dict[str, object]]] = {d: [] for d in all_days}
    cv2.setRNGSeed(seed)

    for idx, day_str in enumerate(dates):
        if day_str not in per_day_clusters:
            continue
        pix_lab = rgb_u8_to_lab(sub_images[idx].reshape(-1, 3))
        _, labels, centers = cv2.kmeans(
            np.ascontiguousarray(pix_lab, dtype=np.float32),
            k,
            None,
            criteria,
            2,
            cv2.KMEANS_PP_CENTERS,
        )
        counts = np.bincount(labels.ravel(), minlength=k)
        shares = counts / float(len(labels))
        centers_rgb = lab_to_rgb_u8(centers)

        diff = centers[:, None, :] - vocab_lab[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        weights = np.exp(-dist2 / (2.0 * (sigma**2)))
        weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)
        cluster_idfs = weights @ vocab_idf

        for c_id in range(k):
            sh = float(shares[c_id])
            if sh < min_cluster_share:
                continue
            idf_val = float(cluster_idfs[c_id])
            score = float(np.sqrt(sh) * idf_val)
            l_val, a_val, b_val = centers[c_id]
            r_val, g_val, bl_val = centers_rgb[c_id]
            per_day_clusters[day_str].append(
                {
                    "lab": np.array([l_val, a_val, b_val], dtype=np.float32),
                    "rgb_r": int(r_val),
                    "rgb_g": int(g_val),
                    "rgb_b": int(bl_val),
                    "lab_l": float(l_val),
                    "lab_a": float(a_val),
                    "lab_b": float(b_val),
                    "share": sh,
                    "idf": idf_val,
                    "tfidf_score": score,
                }
            )

    records: list[dict[str, object]] = []
    for day_str in all_days:
        photo_count = int(np.sum(dates == day_str))
        if photo_count == 0:
            continue
        cands = sorted(per_day_clusters[day_str], key=lambda c: c["tfidf_score"], reverse=True)
        selected: list[dict[str, object]] = []
        selected_indices: set[int] = set()
        for c_idx, cand in enumerate(cands):
            if all(np.linalg.norm(cand["lab"] - s["lab"]) >= min_delta_e for s in selected):
                selected.append(cand)
                selected_indices.add(c_idx)
                if len(selected) == top_k:
                    break
        # Backfill if a single-photo monochromatic day had fewer than top_k separated clusters
        if len(selected) < top_k:
            for c_idx, cand in enumerate(cands):
                if c_idx not in selected_indices:
                    selected.append(cand)
                    selected_indices.add(c_idx)
                    if len(selected) == top_k:
                        break

        score_sum = sum(float(s["tfidf_score"]) for s in selected) or 1.0
        for rank, s in enumerate(selected):
            records.append(
                {
                    "date": day_str,
                    "photo_count": photo_count,
                    "tfidf_rank": rank,
                    "rgb_r": s["rgb_r"],
                    "rgb_g": s["rgb_g"],
                    "rgb_b": s["rgb_b"],
                    "lab_l": s["lab_l"],
                    "lab_a": s["lab_a"],
                    "lab_b": s["lab_b"],
                    "share": s["share"],
                    "idf": s["idf"],
                    "tfidf_score": s["tfidf_score"],
                    "tfidf_weight": float(s["tfidf_score"]) / score_sum,
                }
            )
    return pd.DataFrame.from_records(records)

