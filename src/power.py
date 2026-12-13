"""
Downloads daily weather for one place from NASA POWER (power.larc.nasa.gov).
Free, no sign-up. Used by steps 3, 4 and 8. You don't run this file directly.

NASA POWER is built from NASA's MERRA-2 system, which combines satellite
observations with a weather model, so it covers every place on Earth.
"""

import io
import time

import pandas as pd
import requests

URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = {
    "PRECTOTCORR": "precip_mm",  # all precipitation (rain + snow), mm per day
    "PRECSNOLAND": "snow_mm",    # the part that fell as snow, mm of water per day
    "T2M": "temp_c",             # air temperature at 2 m, degrees C
    "GWETTOP": "soil_top",       # surface soil wetness, 0 (dry) to 1 (soaked)
    "GWETROOT": "soil_root",     # soil wetness down to ~1 m, 0 to 1
}


def download(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Daily weather between `start` and `end` (both like "20000101").

    Returns columns: date, rain_mm, snow_mm, temp_c, soil_top, soil_root.
    rain_mm is LIQUID rain only: snow sits on the ground instead of running
    straight into rivers, so for floods it's the rain that counts.
    """
    params = {"parameters": ",".join(PARAMETERS), "community": "AG",
              "latitude": round(lat, 4), "longitude": round(lon, 4),
              "start": start, "end": end, "format": "CSV"}
    for attempt in range(6):
        try:
            response = requests.get(URL, params=params, timeout=180)
            if response.status_code == 200 and "-END HEADER-" in response.text:
                break
        except requests.RequestException:
            pass
        time.sleep(10 * (attempt + 1))  # server busy: wait, then try again
    else:
        raise RuntimeError(f"NASA POWER failed for ({lat}, {lon})")

    # The CSV starts with a description block that ends with "-END HEADER-"
    df = pd.read_csv(io.StringIO(response.text.split("-END HEADER-", 1)[1]))
    df["date"] = pd.to_datetime((df["YEAR"] * 1000 + df["DOY"]).astype(str), format="%Y%j")
    df = df.rename(columns=PARAMETERS)[["date", *PARAMETERS.values()]]
    values = df.columns.drop("date")
    df[values] = df[values].mask(df[values] == -999)  # -999 = "no data yet"
    df["rain_mm"] = (df["precip_mm"] - df["snow_mm"].fillna(0)).clip(lower=0)
    return df[["date", "rain_mm", "snow_mm", "temp_c", "soil_top", "soil_root"]]
