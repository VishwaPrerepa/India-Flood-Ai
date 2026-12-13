"""
STEP 10: See real floods from space with Sentinel-1 radar satellite images.

Sentinel-1 is a European radar satellite. Radar sees through clouds (monsoon
skies are almost always cloudy), and calm water reflects the radar beam away
like a mirror, so water looks very DARK in radar images.

For three big river floods we compare a dry-season image with an image
taken during the flood, from the same satellite track. Land that is dark
during the flood AND at least 3 dB darker than in the dry season is flood
water. We then measure how many km2 of each district was under water, and
save a picture.

Limits: flooded rice paddies also look like new water, and flooded city
streets look BRIGHT to radar (the signal bounces between water and walls),
so this works best for river floods over farmland. That's why we left out
the Vijayawada city flood.

Source: Microsoft Planetary Computer, which hosts Sentinel-1 data free, with
no account needed. We only download the small area we need, at ~40 m detail.

Run:  python src/10_satellite_floods.py      (a few minutes)
"""

import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import requests
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from scipy.ndimage import median_filter

import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
WATER_DB = -13          # radar darker than this can be water (checked by eye on Assam 2022)
DARKER_DB = 3           # ... and it must be at least this much darker than in the dry season
PIXEL_DEG = 0.0004      # ~44 m pixels
OUT = config.OUTPUTS / "satellite"
OUT.mkdir(exist_ok=True)

# name, area to show (west, south, east, north), flood image dates, dry-season dates
SHOWCASES = [
    {"slug": "assam_2022", "event": "Assam floods, June 2022", "bbox": (90.8, 26.0, 91.8, 26.6),
     "during": "2022-06-23/2022-06-23", "before": "2022-02-20/2022-03-10"},
    {"slug": "bihar_2024", "event": "Bihar Kosi floods, Sept-Oct 2024", "bbox": (86.2, 25.6, 87.1, 26.4),
     "during": "2024-10-06/2024-10-06", "before": "2024-03-01/2024-03-10"},
    {"slug": "punjab_2025", "event": "Punjab floods, Aug 2025", "bbox": (74.55, 31.75, 75.65, 32.35),
     "during": "2025-08-27/2025-08-27", "before": "2025-03-01/2025-03-15"},
]


def find_image(bbox, dates, orbit=None):
    """The Sentinel-1 image covering the area best in a date range."""
    west, south, east, north = bbox
    first, last = dates.split("/")
    full_days = f"{first}T00:00:00Z/{last}T23:59:59Z"  # include the whole of each day
    query = {"collections": ["sentinel-1-rtc"], "bbox": list(bbox), "datetime": full_days, "limit": 50}
    items = requests.post(STAC_URL, json=query, timeout=60).json()["features"]
    if orbit is not None:
        items = [i for i in items if i["properties"].get("sat:relative_orbit") == orbit]
    if not items:
        return None
    centre = ((west + east) / 2, (south + north) / 2)

    def covers(item):  # prefer the image whose footprint contains the area's centre
        from shapely.geometry import Point, shape
        return shape(item["geometry"]).contains(Point(centre))

    items.sort(key=lambda i: (not covers(i), i["properties"]["datetime"]))
    return items[0]


def read_vv(item, token, bbox, width, height):
    """Radar brightness (dB) on our own lon/lat grid, ~44 m pixels."""
    url = f"{item['assets']['vv']['href']}?{token}"
    target_transform = from_bounds(*bbox, width, height)
    out = np.full((height, width), np.nan, dtype="float32")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(url) as src:
            # Read only our area, already shrunk to ~40 m (uses the file's overviews)
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
            window = window_from_bounds(left, bottom, right, top, src.transform)
            scale = max(1, int(40 / abs(src.res[0])))
            rows = max(1, int(window.height / scale))
            cols = max(1, int(window.width / scale))
            data = src.read(1, window=window, out_shape=(rows, cols), boundless=True,
                            fill_value=0, resampling=Resampling.average).astype("float32")
            data[data <= 0] = np.nan
            # Each pixel we read covers `scale` x `scale` original pixels
            window_transform = src.window_transform(window) * Affine.scale(
                window.width / cols, window.height / rows)
            reproject(data, out, src_transform=window_transform, src_crs=src.crs,
                      dst_transform=target_transform, dst_crs="EPSG:4326",
                      resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(out)  # radar brightness in decibels
    # Smooth out radar "speckle" (grainy noise) with a small median filter
    valid = ~np.isnan(db)
    smooth = median_filter(np.where(valid, db, 0), size=3)
    return np.where(valid, smooth, np.nan).astype("float32")


def main():
    token = requests.get(TOKEN_URL, timeout=60).json()["token"]
    districts = gpd.read_file(config.PROCESSED / "districts.geojson")
    rows, captions = [], {}

    for case in SHOWCASES:
        bbox = case["bbox"]
        during = find_image(bbox, case["during"])
        if during is None:
            print(f"No flood image found for {case['event']}")
            continue
        orbit = during["properties"].get("sat:relative_orbit")
        before = find_image(bbox, case["before"], orbit=orbit) or find_image(bbox, case["before"])
        print(f"{case['event']}: dry {before['properties']['datetime'][:10]} vs "
              f"flood {during['properties']['datetime'][:10]} (track {orbit})", flush=True)

        width = int((bbox[2] - bbox[0]) / PIXEL_DEG)
        height = int((bbox[3] - bbox[1]) / PIXEL_DEG)
        db_before = read_vv(before, token, bbox, width, height)
        db_during = read_vv(during, token, bbox, width, height)
        seen = ~np.isnan(db_before) & ~np.isnan(db_during)
        flood = seen & (db_during < WATER_DB) & (db_during - db_before <= -DARKER_DB)

        # Flooded km2 per district inside the picture
        transform = from_bounds(*bbox, width, height)
        lat = np.linspace(bbox[3], bbox[1], height)[:, None]
        pixel_km2 = (PIXEL_DEG * 111.32) ** 2 * np.cos(np.radians(lat)) * np.ones((1, width))
        local = districts.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]]
        for d in local.itertuples():
            inside = rasterize([(d.geometry, 1)], out_shape=(height, width), transform=transform,
                               fill=0, dtype="uint8").astype(bool)
            if inside.sum() < 100:
                continue
            rows.append({"showcase": case["slug"], "event": case["event"],
                         "date_before": before["properties"]["datetime"][:10],
                         "date_flood": during["properties"]["datetime"][:10],
                         "district_id": d.district_id, "district": d.district, "state": d.state,
                         "flooded_km2": round(float(pixel_km2[inside & flood].sum()), 1),
                         "share_of_area_seen": round(float(flood[inside].mean()), 3)})

        # Picture: dry season | during the flood | new water in blue
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
        extent = (bbox[0], bbox[2], bbox[1], bbox[3])
        for ax, db, title in ((axes[0], db_before, f"Dry season, {before['properties']['datetime'][:10]}"),
                              (axes[1], db_during, f"During the flood, {during['properties']['datetime'][:10]}")):
            ax.imshow(db, cmap="gray", vmin=-25, vmax=0, extent=extent)
            ax.set_title(title)
        axes[2].imshow(db_before, cmap="gray", vmin=-25, vmax=0, extent=extent)
        overlay = np.zeros((height, width, 4), dtype="float32")
        overlay[flood] = (0.12, 0.47, 0.95, 0.9)
        axes[2].imshow(overlay, extent=extent)
        axes[2].set_title("New water seen by radar (blue)")
        for ax in axes:
            local.boundary.plot(ax=ax, color="#fcc419", linewidth=0.8)
            ax.set_xlim(bbox[0], bbox[2]); ax.set_ylim(bbox[1], bbox[3])
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(""); ax.set_ylabel("")
        fig.suptitle(f"{case['event']}: Sentinel-1 radar (dark = water). Yellow lines = districts.",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / f"{case['slug']}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        total = sum(r["flooded_km2"] for r in rows if r["showcase"] == case["slug"])
        captions[case["slug"]] = {"event": case["event"], "flood_km2_in_view": round(total)}
        print(f"   {total:,.0f} km2 of new water in view", flush=True)

    if not rows:
        raise SystemExit("No satellite images were found. Check your internet connection.")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "flooded_area_by_district.csv", index=False)
    (OUT / "showcases.json").write_text(json.dumps(captions, indent=2))
    print("\nMost flooded districts seen by radar:")
    print(table.sort_values("flooded_km2", ascending=False).head(12)
          [["event", "district", "flooded_km2"]].to_string(index=False))
    print(f"\nSaved pictures to {OUT}")


if __name__ == "__main__":
    main()
