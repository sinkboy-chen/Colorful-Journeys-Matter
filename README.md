# Colorful Journeys Matter: Mining Characteristic Colors from Travel Photos

Data Mining pet project by **Bo-Yu Chen** (Universitat Pompeu Fabra, Barcelona — Exchange Semester, Fall 2026).

![Chronological Progression of Daily Extracted Colors](figures/report_fig1_progression_strip.png)

![Geographic Comparison of Daily Extracted Colors Across Europe and Iceland](figures/report_fig2_geographic_maps.png)

---

## Goals

This project began with a simple question: what would the daily average color of my phone photos look like across my exchange semester? From hiking the Camino Primitivo across green mountains and villages to seeing glaciers in Iceland straight out of *Interstellar*, I wondered whether averaging RGB values would reveal the icy whites and blues of glaciers, the greens of mountain trails—or instead be dominated by the raw meat packages I photographed in supermarkets just to translate what cut I was buying.

When I computed those daily averages, however, nearly every single day collapsed into the same muted brown and grey. That surprise reshaped my goal into a data mining question: **how can I automatically and systematically extract the vivid, characteristic colors of the places I visited**—and the memories attached to them?

---

## Methods (Questions Driving Each Step)

Over the 111-day window from **August 21, 2026 to December 9, 2026** (`7,806` Google Maps Timeline coordinates and `3,379` camera photos resized to `96×96` RGB), I progressed through five methods—each motivated by a simple question:

1. **Daily Average RGB** — *Does a simple pixel average capture the color of each day?*
2. **Raw $k=3$ k-Means** — *Instead of blending sky, buildings, and shadows into one muddy color, what if we group each day's pixels into 3 clusters and take the largest one?*
3. **Global Vocabulary TF-IDF ($V=64, W=0$)** — *Why use TF-IDF? Can treating each day as a document and a 64-color palette as a vocabulary filter out everyday "stop-colors" like asphalt, walls, and shadows?*
4. **Temporal Exclusion Window ($V=64, W=7$)** — *Do multi-day trips (like 7 days in Iceland) unfairly penalize their own signature colors in IDF if consecutive days are counted against each other?*
5. **Spatial Distance-Weighted IDF ($V=64, L=400\text{ km}$)** — *Can daily latitude and longitude replace the time window—down-weighting nearby days by Haversine distance—to reveal each place's characteristic color?*

---

## Privacy Notice

All raw personal photos (`photos/`) and raw Google Maps Timeline location history (`data/1a2623a3914dab378ef1.json`), along with intermediate caches (`data/`) and generated artifacts (`outputs/`), are **excluded from Git via `.gitignore` for privacy reasons**. Only the code, LaTeX report (`report.tex`), and the two summary figures in `figures/` are committed to the repository.

---

## Repository Structure

```text
lab/
├── README.md
├── report.tex                                  # 3-page IEEE conference report
├── .gitignore                                  # Excludes photos/, data/, outputs/, __pycache__/
├── figures/                                    # Tracked copies of the two report figures
│   ├── report_fig1_progression_strip.png
│   └── report_fig2_geographic_maps.png
├── src/                                        # Reusable core library modules
│   ├── __init__.py
│   ├── location_parser.py                      # Google Maps Timeline JSON parser
│   ├── photo_cache.py                          # EXIF-oriented 96x96 thumbnail cache
│   ├── photo_color_parser.py                   # Date constants & photo listing utilities
│   ├── tfidf_color_methods.py                  # CIELAB k-Means, V=64 TF-IDF, temporal W=7, plots
│   └── spatial_tfidf.py                        # Haversine distance & spatial IDF weighting
├── scripts/                                    # Runnable CLI scripts
│   ├── __init__.py
│   ├── profile_camera.py                       # Profile photo/video counts & formats in photos/
│   ├── clean_photos.py                         # Remove videos & out-of-range files from photos/
│   ├── daily_location.py                       # Export daily_locations.csv & trajectory map
│   └── generate_report_results.py              # Single script to reproduce all report outputs
├── data/                                       # [gitignored] Place Timeline JSON & map here
│   ├── 1a2623a3914dab378ef1.json               # Google Maps Timeline export
│   ├── ne_50m_admin_0_countries.geojson        # Pre-downloaded Natural Earth 1:50m map
│   └── photos_cache_96.npz                     # Auto-generated thumbnail cache
├── photos/                                     # [gitignored] Place raw YYYYMMDD_HHMMSS.jpg photos here
└── outputs/                                    # [gitignored] Generated CSVs & PNG figures
```

---

## How to Reproduce

### 1. Prerequisites

Python 3.11+ with the following packages installed:

```powershell
pip install numpy pandas matplotlib pillow opencv-python scikit-image scipy shapely requests
```

### 2. Place Your Personal Data

- **Photos**: Put your camera `.jpg` photos (named with a `YYYYMMDD` prefix, e.g., `20260821_094352.jpg`) inside `photos/`.
- **Location History**: Export your Google Maps Timeline JSON and place it at `data/1a2623a3914dab378ef1.json` (or update `DEFAULT_JSON_PATH` in `src/location_parser.py`).

### 3. Pre-Download the Vector Map

Download the Natural Earth 1:50m countries GeoJSON into `data/` (required for plotting the geographic maps):

```powershell
python -c "from pathlib import Path; import requests; Path('data').mkdir(exist_ok=True); r = requests.get('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson', timeout=30); r.raise_for_status(); Path('data/ne_50m_admin_0_countries.geojson').write_bytes(r.content)"
```

### 4. Profile & Clean Photos *(Optional)*

Inspect your `photos/` folder, preview what will be removed, and delete videos / out-of-range files:

```powershell
python scripts/profile_camera.py
python scripts/clean_photos.py --dry-run
python scripts/clean_photos.py
```

### 5. Run the Full Pipeline

Run the single master script from the repository root to parse daily locations, build the `96×96` photo cache (once), compute all five methods, and regenerate all CSVs and PNG figures in `outputs/`:

```powershell
python scripts/generate_report_results.py
```

*(You can also run `python scripts/daily_location.py` standalone to validate just the daily coordinates and map.)*

---

## Conclusions

I will be honest: AI did most of the coding and also wrote the quantitative results analysis section, which kind of overcomplicated things. Still, I want to say that this pet project brought back a little of the joy of doing projects from before AI came out. I used to love working on projects very much; I would stay up all night trying out ideas that came to mind and really enjoy it. Since AI arrived, that feeling seemed to disappear—I no longer felt the curiosity of "Can I do it?" or the excitement of thinking hard to hack something together, build a robot for an assignment, play games, or even learn something new. Because of that, I had not built anything just for fun in a while. That changed with this project. I was genuinely curious about what the average colors of my travel photos would look like, and whether I could successfully extract meaningful colors from them.

And it worked! Although I did not mention it in the results section, I saw the colors of the highway from the days I hitchhiked, and the colors of a nightclub from my first time experiencing one in Europe. I was also amazed that the color of the Camino de Santiago was not the green of the mountains, but the blue of the sky—until I realized the trail was high in altitude and we walked right up by the sky for a few days, so it actually made complete sense.

I know AI does many things far better than I can, of course. Yet I felt there is still something AI cannot do: asking "I wonder if it can do this?" or thinking to try TF-IDF with temporal and spatial information. AI only focused on the colors themselves—RGB, HSV, and different color techniques—whereas as the person living it, I knew what other context I had and that I could pull my geolocation from Google Maps. This project was really fun, and I am a bit embarrassed to have relied on AI for the results section when there are so many other interesting things I would have liked to mention—but never mind, because I am hurrying to catch a train to travel to País Vasco this afternoon, so I will leave it here. Above all, the thing I am most proud of is the title I came up with: "Colorful Journeys Matter."
