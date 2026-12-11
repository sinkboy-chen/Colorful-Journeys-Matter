"""Parse daily average latitude and longitude from Google Timeline JSON."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd


DEFAULT_JSON_PATH = Path("data/1a2623a3914dab378ef1.json")
DEFAULT_START_DATE = "2026-08-21"
DEFAULT_END_DATE = "2026-12-09"


def parse_lat_lng(coord_str: str) -> tuple[float, float]:
    """Parse a Google Timeline coordinate string like '41.421°, 2.173°' into floats."""
    cleaned = coord_str.replace("°", "")
    lat_str, lng_str = cleaned.split(",", maxsplit=1)
    return float(lat_str.strip()), float(lng_str.strip())


def extract_timeline_points(
    json_path: Path | str = DEFAULT_JSON_PATH,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Extract timestamped latitude/longitude points from semanticSegments.timelinePath.

    Args:
        json_path: Path to the exported Google Timeline JSON file.
        start_date: Inclusive lower date bound in 'YYYY-MM-DD' format, if given.
        end_date: Inclusive upper date bound in 'YYYY-MM-DD' format, if given.

    Returns:
        DataFrame with columns: timestamp, date, latitude, longitude.
    """
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records: list[dict[str, object]] = []
    for segment in data.get("semanticSegments", []):
        for entry in segment.get("timelinePath", []):
            raw_time = entry.get("time")
            raw_point = entry.get("point")
            if not raw_time or not raw_point:
                continue

            dt = datetime.fromisoformat(raw_time)
            date_str = dt.date().isoformat()
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue

            lat, lng = parse_lat_lng(raw_point)
            records.append(
                {
                    "timestamp": dt,
                    "date": date_str,
                    "latitude": lat,
                    "longitude": lng,
                }
            )

    df = pd.DataFrame.from_records(
        records, columns=["timestamp", "date", "latitude", "longitude"]
    )
    if not df.empty:
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def get_daily_average_locations(
    json_path: Path | str = DEFAULT_JSON_PATH,
    start_date: str | None = DEFAULT_START_DATE,
    end_date: str | None = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """Compute daily average latitude and longitude for days that have location data.

    Days without any timeline points are omitted rather than interpolated.

    Args:
        json_path: Path to the exported Google Timeline JSON file.
        start_date: Inclusive start date ('YYYY-MM-DD').
        end_date: Inclusive end date ('YYYY-MM-DD').

    Returns:
        DataFrame with columns:
        date, avg_latitude, avg_longitude, lat_std, lng_std, point_count.
    """
    points_df = extract_timeline_points(json_path, start_date=start_date, end_date=end_date)
    if points_df.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "avg_latitude",
                "avg_longitude",
                "lat_std",
                "lng_std",
                "point_count",
            ]
        )

    daily = (
        points_df.groupby("date", as_index=False)
        .agg(
            avg_latitude=("latitude", "mean"),
            avg_longitude=("longitude", "mean"),
            lat_std=("latitude", "std"),
            lng_std=("longitude", "std"),
            point_count=("latitude", "count"),
        )
        .dropna(subset=["avg_latitude", "avg_longitude"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily[["lat_std", "lng_std"]] = daily[["lat_std", "lng_std"]].fillna(0.0)
    return daily
