# Daily Location & Photo Color Analysis

Analyze daily average coordinates from Google Timeline against daily average photo colors.

## Folder Structure

```text
lab/
├── 1a2623a3914dab378ef1.json             # Google Timeline export (gitignored)
├── photos/                               # Raw phone photos, e.g. YYYYMMDD_HHMMSS.jpg (gitignored)
├── data/
│   └── ne_50m_admin_0_countries.geojson  # Pre-downloaded Natural Earth 1:50m map (gitignored)
├── outputs/                              # Generated CSV and PNG plots (gitignored)
│   ├── daily_locations.csv
│   └── daily_locations_map.png
├── location_parser.py                    # Reusable Google Timeline parser
├── daily_location.py                     # CSV export & map validation plot
└── README.md
```

## Setup & Prerequisites

Python 3.11+ with `pandas`, `numpy`, `matplotlib`, `shapely`, and `requests`.

### 1. Pre-download the Map

Download the Natural Earth 1:50m countries GeoJSON into `data/`:

```powershell
python -c "from pathlib import Path; import requests; Path('data').mkdir(exist_ok=True); r = requests.get('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson', timeout=30); r.raise_for_status(); Path('data/ne_50m_admin_0_countries.geojson').write_bytes(r.content)"
```

## Usage

### 2. Parse Daily Average Locations (`location_parser.py`)

Import `get_daily_average_locations` from other scripts:

```python
from location_parser import get_daily_average_locations

# Defaults: 1a2623a3914dab378ef1.json, 2026-08-21 to 2026-12-09
daily_df = get_daily_average_locations()
```

Or run a quick check from the terminal:

```powershell
python -c "from location_parser import get_daily_average_locations; print(get_daily_average_locations().head())"
```

### 3. Validate & Plot Daily Locations (`daily_location.py`)

Exports `outputs/daily_locations.csv` and renders `outputs/daily_locations_map.png`:

```powershell
python daily_location.py
```
