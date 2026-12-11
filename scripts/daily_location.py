"""Validate daily average locations by exporting CSV and plotting on a vector map."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import box

from src.location_parser import (
    DEFAULT_END_DATE,
    DEFAULT_JSON_PATH,
    DEFAULT_START_DATE,
    get_daily_average_locations,
)


DEFAULT_GEOJSON_PATH = Path("data/ne_50m_admin_0_countries.geojson")
OUTPUT_DIR = Path("outputs")


def _extract_polygon_patches(geom) -> list[MplPolygon]:
    """Convert a Shapely Polygon or MultiPolygon into Matplotlib Polygon patches."""
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [MplPolygon(np.asarray(geom.exterior.coords), closed=True)]
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        patches: list[MplPolygon] = []
        for part in geom.geoms:
            patches.extend(_extract_polygon_patches(part))
        return patches
    return []


def draw_country_basemap(
    ax: plt.Axes,
    geojson_path: Path | str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Draw Natural Earth country polygons clipped to the given lon/lat bounds."""
    path = Path(geojson_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Map GeoJSON not found at {path}. Download Natural Earth 50m countries GeoJSON first."
        )

    with path.open("r", encoding="utf-8") as f:
        countries = shapely.from_geojson(f.read())

    viewport = box(xlim[0], ylim[0], xlim[1], ylim[1])
    patches: list[MplPolygon] = []
    for geom in countries.geoms:
        if not geom.intersects(viewport):
            continue
        clipped = geom.intersection(viewport)
        patches.extend(_extract_polygon_patches(clipped))

    ax.set_facecolor("#e6f2fa")
    collection = PatchCollection(
        patches,
        facecolor="#f5f5f0",
        edgecolor="#94a3b8",
        linewidth=0.65,
        zorder=1,
    )
    ax.add_collection(collection)


def plot_daily_locations_map(
    daily_df: pd.DataFrame,
    output_path: Path | str = OUTPUT_DIR / "daily_locations_map.png",
    geojson_path: Path | str = DEFAULT_GEOJSON_PATH,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> Path:
    """Render daily average coordinates connected by lines over a vector country map."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    valid_df = daily_df.dropna(subset=["avg_latitude", "avg_longitude"]).sort_values("date")
    date_nums = mdates.date2num(pd.to_datetime(valid_df["date"]))
    vmin = mdates.date2num(pd.to_datetime(start_date))
    vmax = mdates.date2num(pd.to_datetime(end_date))

    lng_min, lng_max = valid_df["avg_longitude"].min(), valid_df["avg_longitude"].max()
    lat_min, lat_max = valid_df["avg_latitude"].min(), valid_df["avg_latitude"].max()
    lng_pad = max(2.5, (lng_max - lng_min) * 0.1)
    lat_pad = max(2.0, (lat_max - lat_min) * 0.08)
    xlim = (lng_min - lng_pad, lng_max + lng_pad)
    ylim = (lat_min - lat_pad, lat_max + lat_pad)

    fig, ax = plt.subplots(figsize=(9, 8.5), constrained_layout=True)
    draw_country_basemap(ax, geojson_path, xlim=xlim, ylim=ylim)

    ax.plot(
        valid_df["avg_longitude"],
        valid_df["avg_latitude"],
        color="#475569",
        linewidth=1.1,
        alpha=0.6,
        zorder=2,
    )

    scatter = ax.scatter(
        valid_df["avg_longitude"],
        valid_df["avg_latitude"],
        c=date_nums,
        cmap="plasma",
        vmin=vmin,
        vmax=vmax,
        s=52,
        edgecolors="white",
        linewidths=0.6,
        alpha=0.95,
        zorder=3,
    )

    mean_lat = 0.5 * (ylim[0] + ylim[1])
    ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    ax.set_title(
        f"Daily Average Coordinates ({start_date} to {end_date}, {len(valid_df)} days)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle="--", color="#cbd5e1", alpha=0.5, zorder=0)

    tick_dates = [
        "2026-08-21",
        "2026-09-05",
        "2026-09-20",
        "2026-10-05",
        "2026-10-20",
        "2026-11-05",
        "2026-11-20",
        "2026-12-09",
    ]
    cbar = fig.colorbar(scatter, ax=ax, orientation="horizontal", fraction=0.04, pad=0.06)
    cbar.set_ticks(mdates.date2num(pd.to_datetime(tick_dates)))
    cbar.ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    cbar.set_label("Date (chronological gradient)")

    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Parse daily averages, export CSV, and generate the validation PNG map."""
    daily_df = get_daily_average_locations(
        DEFAULT_JSON_PATH,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "daily_locations.csv"
    daily_df.to_csv(csv_path, index=False)

    png_path = plot_daily_locations_map(
        daily_df,
        OUTPUT_DIR / "daily_locations_map.png",
        geojson_path=DEFAULT_GEOJSON_PATH,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )

    print(f"Parsed {len(daily_df)} days ({daily_df['date'].min()} to {daily_df['date'].max()})")
    print(f"Total timeline points used: {int(daily_df['point_count'].sum())}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
