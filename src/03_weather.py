"""
STEP 3: Daily weather for every district, 2000 to today.

Source: NASA POWER (free, no sign-up). For every district centre and every
day we get:
  rain_mm    : liquid rain that day (mm). Snow is left out: it sits on the
               mountains instead of running into rivers straight away.
  snow_mm    : snowfall (mm of water)
  temp_c     : air temperature (degrees C)
  soil_top   : surface soil wetness (0 = bone dry, 1 = completely soaked)
  soil_root  : soil wetness down to ~1 m

Why this matters: when the ground is already soaked, new rain can't sink in,
so it runs off into rivers. That's when floods happen.

Each district is saved separately, so if the script stops halfway, just run
it again and it carries on where it left off.

Run:  python src/03_weather.py      (about 10 minutes)
"""

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config
import power

START = "20000101"
CACHE = config.RAW / "power_districts"
CACHE.mkdir(exist_ok=True)


def download_district(row) -> str:
    out = CACHE / f"{row.district_id}.parquet"
    if out.exists():
        return "cached"
    try:
        df = power.download(row.lat, row.lon, START, dt.date.today().strftime("%Y%m%d"))
    except RuntimeError as error:
        return f"FAILED: {row.district} ({error})"
    df["district_id"] = row.district_id
    df.to_parquet(out, index=False)
    return "ok"


def main():
    districts = pd.read_csv(config.PROCESSED / "districts.csv")
    print(f"Downloading NASA POWER weather for {len(districts)} districts ...", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:  # 4 downloads at a time
        for done, result in enumerate(pool.map(download_district, districts.itertuples()), 1):
            if result.startswith("FAILED"):
                print(f"   {result}")
            if done % 50 == 0:
                print(f"   {done}/{len(districts)} districts done", flush=True)

    files = sorted(CACHE.glob("*.parquet"))
    weather = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    weather = weather.dropna(subset=["rain_mm"])
    weather.to_parquet(config.PROCESSED / "weather.parquet", index=False)
    print(f"\nSaved {len(weather):,} rows ({len(files)} districts) to data/processed/weather.parquet")
    print(f"Data runs from {weather['date'].min().date()} to {weather['date'].max().date()}")

    # Quick check: average June-September rain per district each year
    jjas = weather[weather["date"].dt.month.between(6, 9)]
    yearly = jjas.groupby([jjas["date"].dt.year, "district_id"])["rain_mm"].sum()
    print("\nAverage June-September rain per district (mm):")
    print(yearly.groupby(level=0).mean().round(0).to_string())


if __name__ == "__main__":
    main()
