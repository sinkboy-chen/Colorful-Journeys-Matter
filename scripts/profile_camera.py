"""Profile photo and video counts, file formats, and date-range coverage in photos/."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from PIL import Image


PHOTOS_DIR = Path("photos")
START_DATE = "2026-08-21"
END_DATE = "2026-12-09"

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
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp", ".m4v"}


def parse_date_from_name(path: Path) -> str | None:
    """Extract 'YYYY-MM-DD' from a filename starting with 'YYYYMMDD'."""
    prefix = path.name[:8]
    if len(prefix) == 8 and prefix.isdigit():
        try:
            parsed = date(int(prefix[:4]), int(prefix[4:6]), int(prefix[6:8]))
            return parsed.isoformat()
        except ValueError:
            return None
    return None


def _calendar_days(start_date: str, end_date: str) -> list[str]:
    cur = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    out: list[str] = []
    while cur <= end:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def profile_camera(
    photos_dir: Path | str = PHOTOS_DIR,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> dict[str, object]:
    """Collect counts, formats, and date-range stats for media files in photos_dir."""
    root = Path(photos_dir)
    all_files = sorted(p for p in root.rglob("*") if p.is_file())

    photo_exts: Counter[str] = Counter()
    video_exts: Counter[str] = Counter()
    other_exts: Counter[str] = Counter()

    photo_pil_formats: Counter[str] = Counter()
    photo_modes: Counter[str] = Counter()
    unreadable_photos: list[str] = []

    photos_in_range: list[Path] = []
    videos_in_range: list[Path] = []
    photo_days_in_range: Counter[str] = Counter()
    photo_dates_all: list[str] = []
    photos_without_date_name: list[str] = []

    for path in all_files:
        ext = path.suffix.lower() or "<no_ext>"
        date_str = parse_date_from_name(path)

        if ext in PHOTO_EXTS:
            photo_exts[ext] += 1
            try:
                with Image.open(path) as im:
                    photo_pil_formats[str(im.format)] += 1
                    photo_modes[str(im.mode)] += 1
            except Exception:
                unreadable_photos.append(path.name)

            if date_str:
                photo_dates_all.append(date_str)
                if start_date <= date_str <= end_date:
                    photos_in_range.append(path)
                    photo_days_in_range[date_str] += 1
            else:
                photos_without_date_name.append(path.name)

        elif ext in VIDEO_EXTS:
            video_exts[ext] += 1
            if date_str and start_date <= date_str <= end_date:
                videos_in_range.append(path)
        else:
            other_exts[ext] += 1

    calendar = _calendar_days(start_date, end_date)
    missing_photo_days = [d for d in calendar if d not in photo_days_in_range]

    return {
        "total_files": len(all_files),
        "total_photos": sum(photo_exts.values()),
        "total_videos": sum(video_exts.values()),
        "total_other": sum(other_exts.values()),
        "photo_exts": dict(photo_exts),
        "video_exts": dict(video_exts),
        "other_exts": dict(other_exts),
        "photo_pil_formats": dict(photo_pil_formats),
        "photo_modes": dict(photo_modes),
        "unreadable_photos": unreadable_photos,
        "photo_min_date": min(photo_dates_all) if photo_dates_all else None,
        "photo_max_date": max(photo_dates_all) if photo_dates_all else None,
        "photos_without_date_name": photos_without_date_name,
        "range_start": start_date,
        "range_end": end_date,
        "range_calendar_days": len(calendar),
        "photos_in_range": len(photos_in_range),
        "videos_in_range": len(videos_in_range),
        "days_with_photos_in_range": len(photo_days_in_range),
        "missing_photo_days_in_range": missing_photo_days,
        "max_photos_per_day_in_range": max(photo_days_in_range.values()) if photo_days_in_range else 0,
        "min_nonzero_photos_per_day_in_range": min(photo_days_in_range.values()) if photo_days_in_range else 0,
    }


def main() -> None:
    """Run photos directory profiling and print a concise summary."""
    stats = profile_camera()

    print(f"Folder: {PHOTOS_DIR.resolve()}")
    print(f"Total files: {stats['total_files']}")
    print(f"  Photos: {stats['total_photos']} | formats (ext): {stats['photo_exts']}")
    print(f"  Photo PIL header formats: {stats['photo_pil_formats']} | modes: {stats['photo_modes']}")
    print(f"  Videos: {stats['total_videos']} | formats (ext): {stats['video_exts']}")
    if stats["total_other"]:
        print(f"  Other files: {stats['total_other']} | formats (ext): {stats['other_exts']}")
    print(f"  Unreadable photos: {len(stats['unreadable_photos'])}")
    print(f"  Photo date span (from filename): {stats['photo_min_date']} to {stats['photo_max_date']}")
    if stats["photos_without_date_name"]:
        print(f"  Photos without YYYYMMDD prefix: {len(stats['photos_without_date_name'])}")

    print(f"\nRange {stats['range_start']} to {stats['range_end']} ({stats['range_calendar_days']} calendar days):")
    print(f"  Photos in range: {stats['photos_in_range']}")
    print(f"  Videos in range: {stats['videos_in_range']}")
    print(
        f"  Days with >=1 photo: {stats['days_with_photos_in_range']} / {stats['range_calendar_days']} "
        f"(missing: {len(stats['missing_photo_days_in_range'])})"
    )
    print(
        f"  Photos/day (active days): min={stats['min_nonzero_photos_per_day_in_range']}, "
        f"max={stats['max_photos_per_day_in_range']}"
    )
    if stats["missing_photo_days_in_range"]:
        print(f"  Zero-photo days: {stats['missing_photo_days_in_range']}")


if __name__ == "__main__":
    main()
