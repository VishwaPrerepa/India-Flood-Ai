"""
STEP 5: Landscape features: how flood-prone is each district's land?

Water flows downhill and spreads out over flat, low ground near rivers. So
for each district we measure:

  elev_mean      average height above sea level (m)
  slope_mean     average steepness (degrees)
  flat_frac      share of land that is almost flat (slope under 1 degree)
  low_land_frac  share of land less than 10 m above the lowest point within
                 ~10 km (low pockets and river valleys where water collects)
  river_km       length of major rivers flowing through the district
  near_river_frac share of land within 10 km of a major river
  river_size     how big the biggest river is (0 = none, 10 = huge, e.g. Ganga)
  population     how many people live in the district (for "people at risk")

Sources (all free, no sign-up):
  - Copernicus DEM (GLO-90): a height map of the whole world, measured by
    the TanDEM-X radar satellites. We read it from its public copy on AWS.
  - Natural Earth: a public map of the world's major rivers.
  - WorldPop (University of Southampton): where people live in 2020, on a
    1 km grid, estimated from census data plus satellite images of buildings.

Run:  python src/05_land.py      (about 5 minutes)
"""

import zipfile
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import geometry_mask
from rasterio.mask import mask
from rasterio.transform import from_origin
from scipy.ndimage import minimum_filter

import config

# The box around India that we build a height map for
WEST, EAST, SOUTH, NORTH = 68, 98, 6, 37
PIXELS_PER_DEGREE = 300  # ~370 m per pixel: detailed enough for district averages
DEM_URL = ("/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/"
           "Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM.tif")
RIVERS_URL = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip"
POPULATION_URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj/"
                  "2020/IND/ind_ppp_2020_1km_Aggregated_UNadj.tif")
INDIA_EQUAL_AREA = "+proj=aea +lat_1=12 +lat_2=28 +lat_0=20 +lon_0=80 +datum=WGS84 +units=m"


def read_tile(lat_lon):
    """Read one 1x1 degree tile at low resolution. Sea-only tiles don't exist."""
    lat, lon = lat_lon
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(DEM_URL.format(lat=lat, lon=lon)) as src:
                data = src.read(1, out_shape=(PIXELS_PER_DEGREE, PIXELS_PER_DEGREE))
        return lat, lon, data.astype(np.float32)
    except rasterio.errors.RasterioIOError:
        return lat, lon, None


def build_height_map() -> np.ndarray:
    cache = config.RAW / "india_dem_370m.npy"
    if cache.exists():
        return np.load(cache)
    rows = (NORTH - SOUTH) * PIXELS_PER_DEGREE
    cols = (EAST - WEST) * PIXELS_PER_DEGREE
    dem = np.full((rows, cols), np.nan, dtype=np.float32)
    tiles = [(lat, lon) for lat in range(SOUTH, NORTH) for lon in range(WEST, EAST)]
    print(f"Reading {len(tiles)} height-map tiles from Copernicus DEM ...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (lat, lon, data) in enumerate(pool.map(read_tile, tiles), start=1):
            if data is not None:
                r = (NORTH - lat - 1) * PIXELS_PER_DEGREE
                c = (lon - WEST) * PIXELS_PER_DEGREE
                dem[r:r + PIXELS_PER_DEGREE, c:c + PIXELS_PER_DEGREE] = data
            if i % 100 == 0:
                print(f"   {i}/{len(tiles)} tiles", flush=True)
    np.save(cache, dem)
    return dem


def river_features(districts: gpd.GeoDataFrame) -> pd.DataFrame:
    zip_path = config.RAW / "ne_10m_rivers.zip"
    if not zip_path.exists():
        zip_path.write_bytes(requests.get(RIVERS_URL, timeout=120).content)
    rivers = gpd.read_file(f"zip://{zip_path}")
    rivers = rivers.cx[WEST:EAST, SOUTH:NORTH][["scalerank", "name", "geometry"]]

    flat = districts.to_crs(INDIA_EQUAL_AREA)
    rivers = rivers.to_crs(INDIA_EQUAL_AREA)
    river_zone = rivers.buffer(10_000).union_all()  # land within 10 km of a river

    out = []
    for d, shape in zip(districts["district_id"], flat.geometry):
        inside = rivers[rivers.intersects(shape)]
        out.append({
            "district_id": d,
            "river_km": round(inside.intersection(shape).length.sum() / 1000, 1),
            "near_river_frac": round(shape.intersection(river_zone).area / shape.area, 3),
            # Natural Earth ranks rivers 0 (most important) to 10; flip it so big = big
            "river_size": int(10 - inside["scalerank"].min()) if len(inside) else 0,
        })
    return pd.DataFrame(out)


def population(districts: gpd.GeoDataFrame) -> pd.DataFrame:
    """Number of people living in each district (WorldPop 2020)."""
    path = config.RAW / "worldpop_india_2020_1km.tif"
    if not path.exists():
        print("Downloading WorldPop population map (18 MB) ...")
        path.write_bytes(requests.get(POPULATION_URL, timeout=300).content)
    out = []
    with rasterio.open(path) as src:
        for d in districts.itertuples():
            # Add up the people in every 1 km square inside the district
            people, _ = mask(src, [d.geometry], crop=True, filled=False)
            out.append({"district_id": d.district_id, "population": int(people.sum())})
    return pd.DataFrame(out)


def main():
    districts = gpd.read_file(config.PROCESSED / "districts.geojson")
    dem = build_height_map()

    print("Working out low land and slopes ...")
    # Height above the lowest point within ~10 km (31 pixels x 370 m)
    lowest_nearby = minimum_filter(np.nan_to_num(dem, nan=9999), size=31)
    relief = dem - lowest_nearby
    transform = from_origin(WEST, NORTH, 1 / PIXELS_PER_DEGREE, 1 / PIXELS_PER_DEGREE)
    pixel_m = 111_320 / PIXELS_PER_DEGREE

    rows = []
    for d in districts.itertuples():
        # Cut out the part of the map around this district
        minx, miny, maxx, maxy = d.geometry.bounds
        c0 = max(int((minx - WEST) * PIXELS_PER_DEGREE) - 1, 0)
        c1 = int((maxx - WEST) * PIXELS_PER_DEGREE) + 2
        r0 = max(int((NORTH - maxy) * PIXELS_PER_DEGREE) - 1, 0)
        r1 = int((NORTH - miny) * PIXELS_PER_DEGREE) + 2
        window = dem[r0:r1, c0:c1]
        win_transform = transform * transform.translation(c0, r0)
        inside = ~geometry_mask([d.geometry], window.shape, win_transform, all_touched=True)
        inside &= ~np.isnan(window)

        # Slope from how fast height changes between neighbouring pixels
        dy, dx = np.gradient(window, pixel_m, pixel_m * np.cos(np.radians(d.lat)))
        slope = np.degrees(np.arctan(np.hypot(dx, dy)))

        if inside.sum() == 0:
            rows.append({"district_id": d.district_id})
            continue
        rows.append({
            "district_id": d.district_id,
            "elev_mean": round(float(window[inside].mean()), 1),
            "slope_mean": round(float(np.nanmean(slope[inside])), 2),
            "flat_frac": round(float((slope[inside] < 1).mean()), 3),
            "low_land_frac": round(float((relief[r0:r1, c0:c1][inside] < 10).mean()), 3),
        })

    land = (pd.DataFrame(rows)
            .merge(river_features(districts), on="district_id")
            .merge(population(districts), on="district_id"))
    land = districts.drop(columns="geometry").merge(land, on="district_id")
    land.to_csv(config.PROCESSED / "land_features.csv", index=False)
    print(f"\nSaved data/processed/land_features.csv ({len(land)} districts)")
    print(f"Total population: {land['population'].sum() / 1e9:.2f} billion (India 2020: ~1.38)")
    print("\nFlattest, lowest districts (most flood-prone landscapes):")
    cols = ["district", "state", "elev_mean", "flat_frac", "low_land_frac", "river_size"]
    print(land.sort_values(["low_land_frac", "flat_frac"], ascending=False)[cols]
          .head(12).to_string(index=False))


if __name__ == "__main__":
    main()
