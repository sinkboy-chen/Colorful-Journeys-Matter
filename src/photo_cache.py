"""Decode and cache EXIF-oriented photo thumbnails for fast color experiments."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.photo_color_parser import DEFAULT_END_DATE, DEFAULT_PHOTOS_DIR, DEFAULT_START_DATE, list_photos


DEFAULT_CACHE_PATH = Path("data/photos_cache_96.npz")
CACHE_SIZE = 96


def _load_uint8_thumbnail(item: tuple[str, Path], size: int = CACHE_SIZE) -> tuple[str, str, np.ndarray]:
    """Decode one JPEG using draft() + EXIF transpose into a (size, size, 3) uint8 array."""
    date_str, path = item
    with Image.open(path) as im:
        im.draft("RGB", (size * 2, size * 2))
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        resized = oriented.resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.uint8)
    return date_str, path.name, arr


def build_or_load_photo_cache(
    photos_dir: Path | str = DEFAULT_PHOTOS_DIR,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    size: int = CACHE_SIZE,
    max_workers: int = 8,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dates, filenames, images_uint8) from cache, building it once if absent."""
    out = Path(cache_path)
    if out.exists() and not force_rebuild:
        data = np.load(out, allow_pickle=False)
        return data["dates"], data["filenames"], data["images"]

    items = list_photos(photos_dir, start_date=start_date, end_date=end_date)
    if not items:
        raise FileNotFoundError(f"No JPG photos found in {photos_dir} for {start_date}..{end_date}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(lambda item: _load_uint8_thumbnail(item, size=size), items))

    dates = np.array([r[0] for r in results], dtype="U10")
    filenames = np.array([r[1] for r in results])
    images = np.stack([r[2] for r in results], axis=0)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, dates=dates, filenames=filenames, images=images)
    return dates, filenames, images


if __name__ == "__main__":
    d, f, imgs = build_or_load_photo_cache()
    print(f"Cached {len(imgs)} photos | shape={imgs.shape} | unique days={len(np.unique(d))}")
