"""
STEP 4: Rain UPSTREAM: where does each district's river come from?

Big river floods are caused by rain far away. Assam floods when it pours in
Tibet, Arunachal and Bhutan, and Bihar floods when it pours in Nepal. Rain
inside the district is only part of the story.

What this script does:
  1. Downloads HydroBASINS (from HydroSHEDS, free, no sign-up): a map of
     ~10,000 small river basins across South Asia ("level 8", ~1,000 km2
     each). Each basin knows which basin its water flows into next, so we can
     trace every river upstream. (Bigger basins mix tributaries with the main
     river they join. Sikkim's Teesta got lumped in with the whole Brahmaputra,
     so we use the detailed level.)
  2. For each district, finds the BIGGEST river that flows through it, then
     every basin upstream of it, even outside India (Nepal, Tibet, Bhutan...).
  3. Downloads NASA POWER weather for every ~55 km grid cell in those
     upstream areas, 2000 to today.
  4. Saves which grid cells belong to each district's upstream area, so later
     steps can calculate "rain upstream in the last 7 days" and so on.

Run:  python src/04_river_basins.py      (about 10-15 minutes)
"""

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

import config
import power

BASINS_URL = "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_as_lev08_v1c.zip"
INDIA_EQUAL_AREA = "+proj=aea +lat_1=12 +lat_2=28 +lat_0=20 +lon_0=80 +datum=WGS84 +units=m"
# NASA POWER's grid: cells are 0.5 degrees tall and 0.625 degrees wide
CELL_LAT, CELL_LON = 0.5, 0.625
START = "20000101"
CACHE = config.RAW / "power_cells"
CACHE.mkdir(exist_ok=True)


def upstream_of(basins: pd.DataFrame) -> dict:
    """For every basin, the set of basins whose water eventually flows into it."""
    flows_in = {}  # basin -> basins that drain directly into it
    for basin, downstream in zip(basins["HYBAS_ID"], basins["NEXT_DOWN"]):
        flows_in.setdefault(downstream, []).append(basin)

    cache = {}

    def collect(basin):
        if basin not in cache:
            found, stack = {basin}, [basin]
            while stack:  # walk up every branch of the river
                for parent in flows_in.get(stack.pop(), []):
                    if parent not in found:
                        found.add(parent)
                        stack.append(parent)
            cache[basin] = found
        return cache[basin]

    return collect


def cells_in(shape) -> list[tuple[float, float]]:
    """Centres of the NASA POWER grid cells that fall inside a shape."""
    minx, miny, maxx, maxy = shape.bounds
    lats = np.arange(np.ceil((miny + 90) / CELL_LAT) * CELL_LAT - 90, maxy, CELL_LAT)
    lons = np.arange(np.ceil((minx + 180) / CELL_LON) * CELL_LON - 180, maxx, CELL_LON)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    inside = shapely.contains_xy(shape, grid_lon, grid_lat)
    cells = list(zip(grid_lat[inside].round(3), grid_lon[inside].round(3)))
    if not cells:  # small basin between cell centres: use the cell it sits in
        point = shape.representative_point()
        cells = [(round(round((point.y + 90) / CELL_LAT) * CELL_LAT - 90, 3),
                  round(round((point.x + 180) / CELL_LON) * CELL_LON - 180, 3))]
    return cells


def download_cell(cell) -> str:
    lat, lon = cell
    out = CACHE / f"{lat:.3f}_{lon:.3f}.parquet"
    if out.exists():
        return "cached"
    try:
        df = power.download(lat, lon, START, dt.date.today().strftime("%Y%m%d"))
    except RuntimeError as error:
        return f"FAILED {error}"
    df["cell"] = f"{lat:.3f}_{lon:.3f}"
    df.to_parquet(out, index=False)
    return "ok"


def main():
    zip_path = config.RAW / "hybas_as_lev08_v1c.zip"
    if not zip_path.exists():
        print("Downloading HydroBASINS river basins ...")
        zip_path.write_bytes(requests.get(BASINS_URL, timeout=300).content)
    basins = gpd.read_file(f"zip://{zip_path}")
    collect_upstream = upstream_of(basins)
    basins = basins.set_index("HYBAS_ID")

    districts = gpd.read_file(config.PROCESSED / "districts.geojson")
    india = districts.to_crs(INDIA_EQUAL_AREA).union_all()

    # 1. The biggest river through each district: the basin with the largest
    #    upstream area among the basins that cover a real part of the district
    nearby = basins.cx[60:100, 5:40].reset_index()
    pieces = gpd.overlay(districts[["district_id", "area_km2", "geometry"]],
                         nearby[["HYBAS_ID", "UP_AREA", "geometry"]], how="intersection")
    pieces["piece_km2"] = pieces.to_crs(INDIA_EQUAL_AREA).area / 1e6
    real = pieces[(pieces["piece_km2"] >= 50) | (pieces["piece_km2"] >= 0.1 * pieces["area_km2"])]
    main_basin = real.loc[real.groupby("district_id")["UP_AREA"].idxmax(),
                          ["district_id", "HYBAS_ID", "UP_AREA"]]

    # 2. Everything upstream of that basin, and the grid cells covering it
    print("Tracing every district's river upstream ...")
    upstream_sets = {d: collect_upstream(b)
                     for d, b in zip(main_basin["district_id"], main_basin["HYBAS_ID"])}
    needed = sorted(set().union(*upstream_sets.values()))

    # How much of each basin lies inside India (measured once per basin)
    shapes = gpd.GeoSeries(basins.loc[needed, "geometry"], crs=4326).to_crs(INDIA_EQUAL_AREA)
    india_simple = india.simplify(500)
    inside_km2 = pd.Series(shapely.area(shapely.intersection(shapes.values, india_simple)) / 1e6,
                           index=needed)
    basin_km2 = basins.loc[needed, "SUB_AREA"]

    basin_cells = {}
    rows, summary = [], []
    for d, basin in zip(main_basin["district_id"], main_basin["HYBAS_ID"]):
        upstream = list(upstream_sets[d])
        cells = set()
        for b in upstream:
            if b not in basin_cells:
                basin_cells[b] = cells_in(basins.at[b, "geometry"])
            cells.update(basin_cells[b])
        rows += [{"district_id": d, "cell": f"{lat:.3f}_{lon:.3f}"} for lat, lon in cells]
        total_km2 = basin_km2[upstream].sum()
        summary.append({
            "district_id": d,
            "catchment_km2": round(basins.at[basin, "UP_AREA"]),
            "catchment_outside_india": round(max(0.0, 1 - inside_km2[upstream].sum() / total_km2), 3),
            "catchment_cells": len(cells),
        })

    links = pd.DataFrame(rows)
    links.to_csv(config.PROCESSED / "upstream_cells.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(config.PROCESSED / "catchments.csv", index=False)
    all_cells = sorted({tuple(map(float, c.split("_"))) for c in links["cell"]})
    print(f"{len(all_cells)} NASA POWER grid cells cover all the upstream areas")

    # 3. Weather for every upstream grid cell
    print("Downloading NASA POWER weather for each grid cell ...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for done, result in enumerate(pool.map(download_cell, all_cells), 1):
            if result.startswith("FAILED"):
                print(f"   {result}")
            if done % 100 == 0:
                print(f"   {done}/{len(all_cells)} cells done", flush=True)
    cell_weather = pd.concat([pd.read_parquet(f) for f in sorted(CACHE.glob("*.parquet"))],
                             ignore_index=True)
    cell_weather.to_parquet(config.PROCESSED / "cell_weather.parquet", index=False)
    print(f"Saved {len(cell_weather):,} rows to data/processed/cell_weather.parquet")

    # A fun fact for the pitch: whose rivers come mostly from outside India?
    names = pd.read_csv(config.PROCESSED / "districts.csv")[["district_id", "district", "state"]]
    report = summary.merge(names, on="district_id")
    print("\nDistricts whose rivers come mostly from OUTSIDE India:")
    print(report[report["catchment_outside_india"] > 0.5]
          .sort_values("catchment_km2", ascending=False).head(12)
          [["district", "state", "catchment_km2", "catchment_outside_india"]].to_string(index=False))


if __name__ == "__main__":
    main()
