"""Remove non-photo and out-of-range files from photos/ and print a post-clean summary."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from pathlib import Path


DEFAULT_PHOTOS_DIR = Path("photos")
DEFAULT_START_DATE = "2026-08-21"
DEFAULT_END_DATE = "2026-12-09"
PHOTO_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".heic",
    ".heif",
    ".webp",
    ".dng",
    ".raw",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
}


def parse_date_from_name(path: Path) -> str | None:
    """Extract 'YYYY-MM-DD' from a filename starting with 'YYYYMMDD'."""
    prefix = path.name[:8]
    if len(prefix) == 8 and prefix.isdigit():
        try:
            return date(int(prefix[:4]), int(prefix[4:6]), int(prefix[6:8])).isoformat()
        except ValueError:
            return None
    return None


def _format_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    gb = num_bytes / (1024**3)
    mb = num_bytes / (1024**2)
    if gb >= 1.0:
        return f"{gb:.2f} GB ({mb:,.1f} MB)"
    return f"{mb:.2f} MB ({num_bytes:,} bytes)"


def _calendar_days_count(start_date: str, end_date: str) -> int:
    return (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days + 1


def clean_photos(
    photos_dir: Path | str = DEFAULT_PHOTOS_DIR,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    dry_run: bool = False,
) -> dict[str, object]:
    """Delete files in photos_dir that are not photos within [start_date, end_date].

    Returns a dictionary summarizing removed files and the remaining folder state.
    """
    root = Path(photos_dir)
    if not root.exists():
        raise FileNotFoundError(f"Photos directory not found: {root}")

    all_files = sorted(p for p in root.rglob("*") if p.is_file())

    kept_files: list[Path] = []
    removed_reasons: Counter[str] = Counter()
    removed_exts: Counter[str] = Counter()
    removed_bytes = 0

    kept_exts: Counter[str] = Counter()
    kept_days: Counter[str] = Counter()
    kept_bytes = 0

    for path in all_files:
        ext = path.suffix.lower() or "<no_ext>"
        file_size = path.stat().st_size
        date_str = parse_date_from_name(path)

        is_photo = ext in PHOTO_EXTS
        in_range = date_str is not None and (start_date <= date_str <= end_date)

        if is_photo and in_range:
            kept_files.append(path)
            kept_exts[ext] += 1
            kept_days[date_str] += 1
            kept_bytes += file_size
            continue

        if not is_photo:
            reason = "non_photo"
        elif date_str is None:
            reason = "no_date_prefix"
        else:
            reason = "out_of_date_range"

        removed_reasons[reason] += 1
        removed_exts[ext] += 1
        removed_bytes += file_size

        if not dry_run:
            path.unlink()

    if not dry_run:
        for subdir in sorted((d for d in root.rglob("*") if d.is_dir()), reverse=True):
            if not any(subdir.iterdir()):
                subdir.rmdir()

    calendar_days = _calendar_days_count(start_date, end_date)
    kept_dates = sorted(kept_days)
    avg_file_bytes = int(kept_bytes / len(kept_files)) if kept_files else 0
    avg_per_day = (len(kept_files) / len(kept_days)) if kept_days else 0.0

    return {
        "photos_dir": str(root.resolve()),
        "dry_run": dry_run,
        "start_date": start_date,
        "end_date": end_date,
        "calendar_days": calendar_days,
        "initial_files": len(all_files),
        "removed_count": sum(removed_reasons.values()),
        "removed_bytes": removed_bytes,
        "removed_reasons": dict(removed_reasons),
        "removed_exts": dict(removed_exts),
        "remaining_files": len(kept_files),
        "remaining_bytes": kept_bytes,
        "remaining_exts": dict(kept_exts),
        "active_days": len(kept_days),
        "missing_days": calendar_days - len(kept_days),
        "min_date": kept_dates[0] if kept_dates else None,
        "max_date": kept_dates[-1] if kept_dates else None,
        "min_photos_per_day": min(kept_days.values()) if kept_days else 0,
        "max_photos_per_day": max(kept_days.values()) if kept_days else 0,
        "avg_photos_per_day": avg_per_day,
        "avg_photo_bytes": avg_file_bytes,
    }


def print_summary(summary: dict[str, object]) -> None:
    """Print a clear before/removed/after report for clean_photos."""
    mode = "DRY RUN (no files deleted)" if summary["dry_run"] else "CLEANED"
    print(f"=== {mode}: {summary['photos_dir']} ===")
    print(f"Target keep rule: photo extension + date in {summary['start_date']} to {summary['end_date']}")
    print(f"\nRemoved:")
    print(f"  Files removed : {summary['removed_count']} (of {summary['initial_files']} initial files)")
    print(f"  Space freed   : {_format_size(int(summary['removed_bytes']))}")
    print(f"  By reason     : {summary['removed_reasons']}")
    print(f"  By extension  : {summary['removed_exts']}")

    print(f"\nCurrent folder state ({'projected' if summary['dry_run'] else 'after removing'}):")
    print(f"  Remaining photos : {summary['remaining_files']}")
    print(f"  Folder size      : {_format_size(int(summary['remaining_bytes']))}")
    print(f"  Formats          : {summary['remaining_exts']}")
    print(f"  Date span        : {summary['min_date']} to {summary['max_date']}")
    print(
        f"  Days covered     : {summary['active_days']} / {summary['calendar_days']} "
        f"(missing: {summary['missing_days']})"
    )
    print(
        f"  Photos per day   : min={summary['min_photos_per_day']}, "
        f"max={summary['max_photos_per_day']}, avg={summary['avg_photos_per_day']:.1f}"
    )
    print(f"  Avg photo size   : {_format_size(int(summary['avg_photo_bytes']))}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove non-photo and out-of-range files from photos/ and print summary."
    )
    parser.add_argument("--dir", default=str(DEFAULT_PHOTOS_DIR), help="Photos directory (default: photos)")
    parser.add_argument("--start", default=DEFAULT_START_DATE, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=DEFAULT_END_DATE, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be removed without deleting any files.",
    )
    args = parser.parse_args()

    summary = clean_photos(
        photos_dir=args.dir,
        start_date=args.start,
        end_date=args.end,
        dry_run=args.dry_run,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
