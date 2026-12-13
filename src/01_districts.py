"""
STEP 1: Get the map of every district in India.

What this script does, in plain English:
  1. Downloads the outline of every Indian state and district from
     geoBoundaries (free, open data based on the Government's LGD directory).
  2. Works out which state each district belongs to.
  3. Gives each district a unique ID (names repeat: there is an Aurangabad
     in both Bihar and Maharashtra, for example).
  4. Finds the centre point of each district (used for live weather forecasts).
  5. Saves everything and draws a map so you can check it worked.

Run it from the project folder with:
    python src/01_districts.py
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import requests

from config import OUTPUTS, PROCESSED, RAW  # where files are saved (see config.py)

# Islands far from the mainland: no river floods in the usual sense, and they
# make the map tiny. Remove names from this list if you want them back.
SKIP_STATES = ["Andaman & Nicobar", "Lakshadweep"]

# An equal-area map projection for India, so area numbers are correct
INDIA_EQUAL_AREA = "+proj=aea +lat_1=12 +lat_2=28 +lat_0=20 +lon_0=80 +datum=WGS84 +units=m"


def download_boundaries(level: str) -> gpd.GeoDataFrame:
    """Download India's boundaries. level = "ADM1" (states) or "ADM2" (districts)."""
    local_file = RAW / f"india_{level}.geojson"
    if not local_file.exists():  # only download once, then reuse the saved copy
        print(f"Asking geoBoundaries where to download India {level} ...")
        info = requests.get(
            f"https://www.geoboundaries.org/api/current/gbOpen/IND/{level}/", timeout=60
        ).json()
        url = info["simplifiedGeometryGeoJSON"]  # smaller file, accurate enough for us
        print(f"Downloading {url}")
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        local_file.write_bytes(response.content)
    return gpd.read_file(local_file)


def main():
    states = download_boundaries("ADM1")[["shapeName", "geometry"]]
    states = states.rename(columns={"shapeName": "state"})
    districts = download_boundaries("ADM2")

    # 1. Which state is each district in? (check where a point inside it falls)
    points = districts.copy()
    points["geometry"] = districts.geometry.representative_point()
    joined = gpd.sjoin(points, states, how="left", predicate="within")
    districts["state"] = joined["state"].values

    # A few districts on a state border may not match; use the nearest state
    missing = districts["state"].isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(points[missing].to_crs(INDIA_EQUAL_AREA),
                                    states.to_crs(INDIA_EQUAL_AREA), how="left")
        districts.loc[missing, "state"] = nearest["state"].values

    districts = districts[~districts["state"].isin(SKIP_STATES)].copy()

    # 2. Tidy columns and give a unique ID
    districts = districts.rename(columns={"shapeName": "district", "shapeID": "district_id"})
    districts = districts[["district_id", "district", "state", "geometry"]]
    districts = districts.sort_values(["state", "district"]).reset_index(drop=True)

    # 3. Centre point and area of each district
    flat = districts.to_crs(INDIA_EQUAL_AREA)
    centres = flat.geometry.centroid.to_crs(epsg=4326)
    districts["lat"] = centres.y.round(4)
    districts["lon"] = centres.x.round(4)
    districts["area_km2"] = (flat.area / 1e6).round(1)

    # 4. Save
    districts.to_file(PROCESSED / "districts.geojson", driver="GeoJSON")
    districts.drop(columns="geometry").to_csv(PROCESSED / "districts.csv", index=False)

    print(f"\nFound {len(districts)} districts in {districts['state'].nunique()} states/UTs.\n")
    print("Districts per state:")
    print(districts["state"].value_counts().to_string())

    # 5. Draw a map to check it worked
    fig, ax = plt.subplots(figsize=(10, 11))
    # Give each state its own colour (India has more states than one palette has colours)
    from matplotlib.colors import ListedColormap
    palette = ListedColormap(plt.cm.tab20.colors + plt.cm.tab20b.colors)
    districts.plot(ax=ax, column="state", cmap=palette, edgecolor="white", linewidth=0.2)
    ax.set_title(f"India: {len(districts)} districts")
    ax.set_axis_off()
    picture = OUTPUTS / "01_india_districts.png"
    fig.savefig(picture, dpi=130, bbox_inches="tight")
    print(f"\nSaved map picture to {picture}")


if __name__ == "__main__":
    main()
