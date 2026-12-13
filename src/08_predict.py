"""
STEP 8: Live prediction: flood risk for every district over the next 7 days,
and HOW SURE the AI is about it.

  1. Gets the last ~75 days of weather from NASA POWER (the same source the
     model was trained on), for every district AND every upstream grid cell.
  2. NASA POWER runs ~5 days behind, so the most recent days and the next
     7 days come from Open-Meteo's weather forecast (free, no sign-up).
  3. The main forecast gives each district a risk level, exactly as tested
     on the real 2024-25 floods (step 9).
  4. ENSEMBLE: weather forecasts are never certain, so we also download 31
     different versions of the rain forecast (the US weather service's GFS
     ensemble), run the AI on every version with every model, and see how far
     the answers spread. That gives each district a likely range, the share
     of scenarios at each risk level, and a confidence rating.
  5. DATA CHECKS: missing, delayed or suspicious data lowers the confidence,
     and forecasts beyond anything in the training years are flagged.
  6. Saves outputs/predictions_latest.csv (what the web app shows) and adds
     today's run to outputs/prediction_history.parquet.

Run:  python src/08_predict.py      (about 15-20 minutes the first time each
day, mostly downloading. Downloads are reused for a few hours.)
      python src/08_predict.py --no-ensemble   (skip the 31 weather versions)
Run it once a day, or just before your demo, to refresh the map.
"""

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import config
import features
import model
import power
import uncertainty

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
ENSEMBLE_MODEL = "gfs025"  # GFS ensemble: 31 versions of the forecast
HISTORY_DAYS = 75


def cached(name: str, hours: float, download):
    """Reuse a recent download (so running twice can't overload the free API)."""
    path = config.RAW / f"{name}.parquet"
    if path.exists() and time.time() - path.stat().st_mtime < hours * 3600:
        return pd.read_parquet(path)
    table = download()
    table.to_parquet(path, index=False)
    return table


def recent_power(points: pd.DataFrame, folder_name: str) -> pd.DataFrame:
    """Last ~75 days of NASA POWER weather for each point (id, lat, lon).
    Each point's download is reused for 12 hours."""
    folder = config.RAW / folder_name
    folder.mkdir(exist_ok=True)
    today = dt.date.today()
    start = (today - dt.timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d")

    def one(point):
        out = folder / f"{point.id}.parquet"
        if out.exists() and time.time() - out.stat().st_mtime < 12 * 3600:
            return pd.read_parquet(out)
        try:
            df = power.download(point.lat, point.lon, start, today.strftime("%Y%m%d"))
        except RuntimeError:
            return None  # server busy: we'll try this one again at the end
        df["id"] = point.id
        df.to_parquet(out, index=False)
        return df

    frames, failed = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:  # 4 at a time, to be kind to the server
        for done, (point, df) in enumerate(zip(points.itertuples(),
                                               pool.map(one, points.itertuples())), 1):
            if df is None:
                failed.append(point)
            else:
                frames.append(df)
            if done % 250 == 0:
                print(f"   {done}/{len(points)}", flush=True)

    # Try the failed ones again, one at a time, after a short pause
    for point in failed:
        time.sleep(5)
        df = one(point)
        if df is None:
            print(f"   !! no NASA POWER data for {point.id}; using the forecast data instead")
        else:
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def get_json(url: str, params: dict):
    """Call an Open-Meteo API, waiting and retrying if it says 'slow down'."""
    for attempt in range(6):
        response = requests.get(url, timeout=180, params=params)
        if response.status_code != 429:
            break
        time.sleep(30 * (attempt + 1))
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, list) else [data]


def forecast(points: pd.DataFrame) -> pd.DataFrame:
    """Open-Meteo main forecast: the past 10 days and next 7 days for each
    point. Rain counts liquid rain only (rain + showers), like in training."""
    frames = []
    for start in range(0, len(points), 100):  # 100 places per request
        chunk = points.iloc[start:start + 100]
        places = get_json(FORECAST_URL, {
            "latitude": ",".join(chunk["lat"].round(4).astype(str)),
            "longitude": ",".join(chunk["lon"].round(4).astype(str)),
            "daily": "rain_sum,showers_sum,snowfall_sum,temperature_2m_mean",
            "past_days": 10, "forecast_days": 7, "timezone": "Asia/Kolkata"})
        for point_id, place in zip(chunk["id"], places):
            d = place["daily"]
            frames.append(pd.DataFrame({
                "date": pd.to_datetime(d["time"]), "id": point_id,
                "rain_mm": pd.Series(d["rain_sum"], dtype=float).fillna(0)
                           + pd.Series(d["showers_sum"], dtype=float).fillna(0),
                "snow_mm": pd.Series(d["snowfall_sum"], dtype=float),  # 1 cm snow ~ 1 mm water
                "temp_c": pd.Series(d["temperature_2m_mean"], dtype=float)}))
        time.sleep(20)  # stay under the free API's per-minute limit
    return pd.concat(frames, ignore_index=True)


def ensemble(points: pd.DataFrame) -> pd.DataFrame:
    """31 versions of the 7-day rain forecast for each point (the GFS ensemble).
    Each version starts from slightly different weather, to show how far the
    forecast could go either way. Returns columns: date, id, member, rain_mm."""
    frames = []
    for start in range(0, len(points), 50):  # 50 places per request (31 versions each)
        chunk = points.iloc[start:start + 50]
        places = get_json(ENSEMBLE_URL, {
            "latitude": ",".join(chunk["lat"].round(4).astype(str)),
            "longitude": ",".join(chunk["lon"].round(4).astype(str)),
            "daily": "precipitation_sum", "forecast_days": 7, "models": ENSEMBLE_MODEL,
            "timezone": "Asia/Kolkata"})
        for point_id, place in zip(chunk["id"], places):
            d = place["daily"]
            members = [k for k in d if k.startswith("precipitation_sum")]
            table = pd.DataFrame({k: pd.Series(d[k], dtype=float) for k in members})
            table = table.apply(lambda col: col.fillna(table.mean(axis=1)))  # rare gaps
            table["date"] = pd.to_datetime(d["time"])
            long = table.melt(id_vars="date", var_name="member", value_name="rain_mm")
            long["id"] = point_id
            frames.append(long)
        print(f"   weather versions: {min(start + 50, len(points))}/{len(points)} districts",
              flush=True)
        time.sleep(20)  # each request counts as many calls (one per version)
    return pd.concat(frames, ignore_index=True)


def combine(power_df, forecast_df, column, days, ids):
    """One row per day, one column per point: NASA POWER where it has data,
    Open-Meteo for the most recent days and the forecast."""
    def wide(df):
        return (df.pivot_table(index="date", columns="id", values=column)
                .reindex(index=days, columns=ids))
    table = wide(power_df)
    if forecast_df is not None and column in forecast_df:
        table = table.combine_first(wide(forecast_df))
    return table


def predict_rows(daily, districts, static, models, info, today):
    """Features and every model's score for each district, for one version of
    the weather. Returns (feature rows, scores with shape models x districts)."""
    f = features.weather_features(daily, districts, static)
    rows = (features.to_rows(f, [today])
            .merge(static[["district_id", *features.STATIC_FEATURES]], on="district_id")
            .set_index("district_id").reindex(districts["district_id"]).reset_index())
    return rows, model.predict_all(models, rows[info["features"]])


def weather_versions(daily, ens, districts, today):
    """Turn the 31 ensemble forecasts into 31 complete versions of the weather.

    Each version is re-centred on the main forecast: we keep the version's
    pattern (wetter or drier than average, which days rain hardest) but scale
    it so that the AVERAGE of all versions matches the main forecast, which is
    the one tested on real floods. Rain upstream (often outside India, where we
    have no district points) is scaled by how much wetter or drier that
    version is within 300 km of the district: an approximation.
    """
    ids = districts["district_id"]
    future = daily["rain"].index >= today
    main = daily["rain"].loc[future]                      # 7 days x districts
    main_week = main.sum()
    tables = {m: g.pivot_table(index="date", columns="id", values="rain_mm")
                   .reindex(index=main.index, columns=ids)
              for m, g in ens.groupby("member")}
    ens_mean_week = sum(t.sum() for t in tables.values()) / len(tables)
    scale = ((main_week + 2) / (ens_mean_week + 2)).clip(0.25, 4).fillna(1)
    near = features.neighbour_weights(districts, 300)
    main_region = near @ main_week.to_numpy()

    versions, weeks, up_weeks = [], [], []
    for table in tables.values():
        rain = (table * scale).fillna(main)                # missing district: main forecast
        region_ratio = np.clip((near @ rain.sum().to_numpy() + 2) / (main_region + 2), 0.25, 4)
        version = {name: t.copy() for name, t in daily.items()}
        version["rain"].loc[future] = rain.to_numpy()
        version["up_rain"].loc[future] = daily["up_rain"].loc[future].to_numpy() * region_ratio
        versions.append(version)
        weeks.append(rain.sum().to_numpy())
        up_weeks.append(version["up_rain"].loc[future].sum().to_numpy())
    return versions, np.array(weeks), np.array(up_weeks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ensemble", action="store_true",
                        help="skip the 31 weather versions (faster, no confidence ranges)")
    args = parser.parse_args()

    districts = pd.read_csv(config.PROCESSED / "districts.csv")
    static = pd.read_csv(config.PROCESSED / "static_features.csv")
    links = pd.read_csv(config.PROCESSED / "upstream_cells.csv")
    models, info = model.load()
    levels = info["alert_levels"]
    today = pd.Timestamp(dt.date.today())
    days = pd.date_range(today - pd.Timedelta(days=HISTORY_DAYS), today + pd.Timedelta(days=6))
    ids = districts["district_id"]

    district_points = districts.rename(columns={"district_id": "id"})[["id", "lat", "lon"]]
    cell_ids = sorted(links["cell"].unique())
    cell_points = pd.DataFrame({"id": cell_ids,
                                "lat": [float(c.split("_")[0]) for c in cell_ids],
                                "lon": [float(c.split("_")[1]) for c in cell_ids]})

    print(f"Recent weather from NASA POWER: {len(district_points)} districts ...", flush=True)
    power_districts = recent_power(district_points, "recent_districts")
    print(f"Recent weather from NASA POWER: {len(cell_points)} upstream grid cells ...", flush=True)
    power_cells = recent_power(cell_points, "recent_cells")
    print("Main 7-day forecast from Open-Meteo ...", flush=True)
    forecast_districts = cached("forecast_districts", 3, lambda: forecast(district_points))
    forecast_cells = cached("forecast_cells", 3, lambda: forecast(cell_points))

    daily = {
        "rain": combine(power_districts, forecast_districts, "rain_mm", days, ids),
        "temp": combine(power_districts, forecast_districts, "temp_c", days, ids),
        "soil_top": combine(power_districts, None, "soil_top", days, ids),
        "soil_root": combine(power_districts, None, "soil_root", days, ids),
    }
    for name, column in [("up_rain", "rain_mm"), ("up_snow", "snow_mm"), ("up_temp", "temp_c")]:
        cells = combine(power_cells, forecast_cells, column, days, cell_ids)
        daily[name] = features.upstream_average(cells, links, ids)

    # ---- The main forecast (the one tested on real floods) --------------------
    rows, every_model = predict_rows(daily, districts, static, models, info, today)
    rows = rows.merge(static[["district_id", "district", "state", "population"]], on="district_id")
    central = every_model.mean(axis=0)
    rows["probability"] = central
    rows["chance"] = model.calibrate(central, info)
    rows["risk_level"] = uncertainty.level_of(central, levels)
    rows["reasons"] = model.explain(models, rows[info["features"]])

    # ---- Ensemble: 31 versions of the weather x every model --------------------
    ens = None
    if not args.no_ensemble:
        print("31 versions of the rain forecast (GFS ensemble) ...", flush=True)
        try:
            ens = cached("ensemble_districts", 6, lambda: ensemble(district_points))
        except Exception as error:  # no internet, API busy...: carry on without
            print(f"   !! couldn't get the weather versions ({error}); continuing without them")
    if ens is not None:
        versions, rain_weeks, up_weeks = weather_versions(daily, ens, districts, today)
        print(f"Running the AI on {len(versions)} weather versions x {len(models)} models ...",
              flush=True)
        cube = np.array([predict_rows(v, districts, static, models, info, today)[1]
                         for v in versions])            # versions x models x districts
    else:
        cube = every_model[None, :, :]                  # only the models' disagreement
        rain_weeks = rows["rain_next_7d"].to_numpy()[None, :]
        up_weeks = rows["up_rain_next_7d"].to_numpy()[None, :]

    summary = uncertainty.summarise(cube, central, levels)
    if ens is None:
        summary["agreement"] = np.nan                   # can't judge the weather's uncertainty
    summary["district_id"] = ids.to_numpy()
    summary["chance_low"] = model.calibrate(summary["score_p10"], info)
    summary["chance_high"] = model.calibrate(summary["score_p90"], info)
    summary["rain_p10"], summary["rain_p50"], summary["rain_p90"] = np.percentile(
        rain_weeks, [10, 50, 90], axis=0)
    summary["rain_share_under_50"] = (rain_weeks < 50).mean(axis=0)
    summary["rain_share_50_150"] = ((rain_weeks >= 50) & (rain_weeks < 150)).mean(axis=0)
    summary["rain_share_over_150"] = (rain_weeks >= 150).mean(axis=0)
    up_high = pd.Series(np.percentile(up_weeks, 90, axis=0), index=ids)

    # ---- Data checks and "never seen before" ---------------------------------
    nasa_rain = combine(power_districts, None, "rain_mm", days, ids)
    other_rain = (forecast_districts.pivot_table(index="date", columns="id", values="rain_mm")
                  .reindex(index=days, columns=ids))
    checks = uncertainty.data_checks(nasa_rain, other_rain, daily["soil_root"], today)
    unseen = uncertainty.never_seen(summary.set_index("district_id")["rain_p90"], up_high, static)

    rows = (rows.merge(summary, on="district_id").merge(checks, on="district_id")
                .merge(unseen, on="district_id"))
    rated = pd.DataFrame([uncertainty.confidence(r) for r in rows.itertuples()],
                         columns=["confidence", "confidence_reason"], index=rows.index)
    rows = rows.join(rated)

    # ---- How fresh is the data? (new observations are folded in every run) ---
    last_nasa = nasa_rain[nasa_rain.index < today].apply(lambda col: col.last_valid_index())
    nasa_until = pd.to_datetime(last_nasa.dropna()).median().normalize()
    run_info = {
        "run_time": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "forecast_for": f"{today.date()} to {(today + pd.Timedelta(days=6)).date()}",
        "nasa_data_until": str(nasa_until.date()),
        "days_from_forecast_model": int((today - nasa_until).days - 1),
        "weather_versions": int(cube.shape[0]) if ens is not None else 0,
        "ensemble_source": "GFS ensemble (NOAA), 31 versions, via Open-Meteo" if ens is not None
                           else "not available this run",
        "ai_models": len(models),
    }
    (config.OUTPUTS / "run_info.json").write_text(json.dumps(run_info, indent=2))

    # ---- Save ------------------------------------------------------------------
    keep = ["district_id", "district", "state", "population", "probability", "chance",
            "chance_low", "chance_high", "risk_level", "confidence", "confidence_reason",
            "share_low", "share_watch", "share_warning", "share_severe", "share_warning_plus",
            "agreement", "weather_spread", "model_spread", "rain_7d", "rain_next_7d",
            "rain_p10", "rain_p50", "rain_p90", "rain_share_under_50", "rain_share_50_150",
            "rain_share_over_150", "region_rain_next_7d", "up_rain_next_7d",
            "catchment_outside_india", "soil_root", "data_quality", "data_notes",
            "never_seen", "never_seen_note", "reasons"]
    out = rows[keep].sort_values("probability", ascending=False)
    out.insert(0, "forecast_for", run_info["forecast_for"])
    out.to_csv(config.OUTPUTS / "predictions_latest.csv", index=False)
    daily["rain"].loc[today:].T.to_csv(config.OUTPUTS / "forecast_rain_latest.csv")
    rows[["district_id", *info["features"]]].to_parquet(config.OUTPUTS / "live_features.parquet",
                                                        index=False)

    history_file = config.OUTPUTS / "prediction_history.parquet"
    run = out[["district_id", "probability", "chance", "chance_low", "chance_high",
               "risk_level", "confidence"]].assign(run_date=today)
    if history_file.exists():
        run = pd.concat([pd.read_parquet(history_file), run])
        run = run.drop_duplicates(["run_date", "district_id"], keep="last")
    run.to_parquet(history_file, index=False)

    # ---- Report ------------------------------------------------------------------
    assert (out["chance_low"] <= out["chance_high"] + 1e-9).all()
    shares = out[["share_low", "share_watch", "share_warning", "share_severe"]].sum(axis=1)
    assert np.allclose(shares, 1)
    print(f"\nSaved outputs/predictions_latest.csv ({len(out)} districts). "
          f"NASA data until {run_info['nasa_data_until']}, then forecast model.")
    print(out["risk_level"].value_counts().to_string())
    print("\nConfidence:", out["confidence"].value_counts().to_dict())
    print("Data needs checking in", int((out["data_quality"] != "Good").sum()), "districts;",
          "'never seen before' rain in", int(out["never_seen"].sum()))
    print("\nHighest-risk districts this week:")
    show = out.head(10).assign(likely=lambda t: (100 * t["chance_low"]).round(1).astype(str) + "-"
                               + (100 * t["chance_high"]).round(1).astype(str) + "%")
    print(show[["district", "state", "risk_level", "chance", "likely", "share_warning_plus",
                "confidence", "rain_next_7d"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
