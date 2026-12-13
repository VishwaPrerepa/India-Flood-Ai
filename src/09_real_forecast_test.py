"""
STEP 9: The real test. Would the AI have warned about the big floods of
2024 and 2025, using ONLY the forecasts that existed before they happened?

Why this matters: in step 7 the "forecast" was the rain that actually fell.
Real forecasts are less accurate. Open-Meteo keeps an archive of what its
forecasts said 1, 2, 3 ... 7 days ahead (from 2024 on), so we can replay
history honestly:

  - data/manual/floods_2024_2025.csv lists 7 big floods (Assam, Himachal,
    Tripura, Gujarat, Vijayawada/Khammam, Bihar, Punjab) with their
    districts, start dates and the news/official source for each.
    None of them were used in training (training ended in 2019).
  - For each flood we stand 1 to 6 days before it started, give the AI the
    weather up to that day plus the forecast as it was issued that day,
    and record the risk level it would have shown.
  - We also show the same with a "perfect" forecast (the rain that really
    fell), and with the simple rain rule, for comparison.

Run:  python src/09_real_forecast_test.py      (about 20 minutes the first
time, mostly downloading archived forecasts. They're saved for next time.)
"""

import time

import numpy as np
import pandas as pd
import requests

import config
import features
import model

ARCHIVE_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
EVENTS_FILE = config.MANUAL / "floods_2024_2025.csv"
LEADS = [1, 2, 3, 4, 5, 6]  # days before the flood started
NEIGHBOUR_KM = 450          # forecasts are also needed around the state (regional rain)
CACHE = config.RAW / "archived_forecasts"
CACHE.mkdir(exist_ok=True)
LEAD_VARIABLES = [f"precipitation_previous_day{k}" for k in range(1, 8)]


def archived_forecasts(points: pd.DataFrame, first_day, last_day, name: str) -> pd.DataFrame:
    """Daily rain forecasts made 1-7 days ahead, from Open-Meteo's archive.
    Returns columns: date, id, lead (days ahead), rain_mm."""
    cache = CACHE / f"{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frames = []
    for start in range(0, len(points), 50):  # 50 places per request
        chunk = points.iloc[start:start + 50]
        for attempt in range(6):
            response = requests.get(ARCHIVE_URL, timeout=180, params={
                "latitude": ",".join(chunk["lat"].round(4).astype(str)),
                "longitude": ",".join(chunk["lon"].round(4).astype(str)),
                "hourly": ",".join(LEAD_VARIABLES),
                "start_date": str(first_day.date()), "end_date": str(last_day.date()),
                "timezone": "Asia/Kolkata"})
            if response.status_code != 429:
                break
            time.sleep(60)  # "slow down": wait and retry
        response.raise_for_status()
        places = response.json()
        places = places if isinstance(places, list) else [places]
        for point_id, place in zip(chunk["id"], places):
            hourly = pd.DataFrame(place["hourly"])
            hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()
            daily = hourly.groupby("date")[LEAD_VARIABLES].sum(min_count=1)
            daily.columns = range(1, 8)
            long = daily.stack().rename("rain_mm").reset_index()
            long.columns = ["date", "lead", "rain_mm"]
            long["id"] = point_id
            frames.append(long)
        print(f"   archived forecasts: {min(start + 50, len(points))}/{len(points)} places",
              flush=True)
        time.sleep(8)  # stay under the free API's per-minute limit
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(cache, index=False)
    return result


def as_issued(forecast: pd.DataFrame, issue, ids) -> pd.DataFrame:
    """The 7-day forecast as it looked on the morning of `issue`: day issue+k
    comes from the run made k+1 days before that day."""
    days = pd.date_range(issue, periods=7)
    wanted = pd.DataFrame({"date": days, "lead": range(1, 8)})
    table = forecast.merge(wanted, on=["date", "lead"])
    return table.pivot(index="date", columns="id", values="rain_mm").reindex(index=days, columns=ids)


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def main():
    models, info = model.load()
    levels = info["alert_levels"]
    districts = pd.read_csv(config.PROCESSED / "districts.csv")
    static = pd.read_csv(config.PROCESSED / "static_features.csv")
    links = pd.read_csv(config.PROCESSED / "upstream_cells.csv")
    events = pd.read_csv(EVENTS_FILE, parse_dates=["start_date"])
    events = events.merge(districts[["district_id", "district", "state"]],
                          on=["district", "state"], how="left")
    if events["district_id"].isna().any():
        missing = events[events["district_id"].isna()][["event", "district", "state"]]
        raise SystemExit(f"These districts aren't on our map:\n{missing}")

    # Observed weather (NASA POWER), as wide daily tables
    ids = districts["district_id"]
    weather = pd.read_parquet(config.PROCESSED / "weather.parquet")
    observed = {name: weather.pivot(index="date", columns="district_id", values=col)
                              .reindex(columns=ids).asfreq("D")
                for name, col in [("rain", "rain_mm"), ("soil_top", "soil_top"),
                                  ("soil_root", "soil_root"), ("temp", "temp_c")]}
    cell_ids = sorted(links["cell"].unique())
    cells = pd.read_parquet(config.PROCESSED / "cell_weather.parquet")
    cell_obs = {col: cells.pivot(index="date", columns="cell", values=col)
                          .reindex(index=observed["rain"].index, columns=cell_ids)
                for col in ["rain_mm", "snow_mm", "temp_c"]}
    cell_points = pd.DataFrame({"id": cell_ids,
                                "lat": [float(c.split("_")[0]) for c in cell_ids],
                                "lon": [float(c.split("_")[1]) for c in cell_ids]})

    records = []
    for (event, start), flooded in events.groupby(["event", "start_date"]):
        states = flooded["state"].unique()
        judged = districts[districts["state"].isin(states)]  # every district in those states
        print(f"\n{event} (started {start.date()}): {len(flooded)} flooded districts, "
              f"judging all {len(judged)} districts in {', '.join(states)}", flush=True)

        # Which places need forecasts: districts near the state, and the
        # upstream grid cells of the state's districts
        near = np.zeros(len(districts), dtype=bool)
        for row in judged.itertuples():
            near |= km_between(row.lat, row.lon, districts["lat"], districts["lon"]) <= NEIGHBOUR_KM
        district_points = districts[near].rename(columns={"district_id": "id"})[["id", "lat", "lon"]]
        needed_cells = links[links["district_id"].isin(judged["district_id"])]["cell"].unique()
        points = pd.concat([district_points,
                            cell_points[cell_points["id"].isin(needed_cells)]], ignore_index=True)
        first_day = start - pd.Timedelta(days=max(LEADS))
        last_day = start + pd.Timedelta(days=6 - min(LEADS))
        slug = "".join(ch if ch.isalnum() else "_" for ch in f"{event}_{start.date()}").lower()
        forecast = archived_forecasts(points, first_day, last_day, slug)

        for lead in LEADS:
            issue = start - pd.Timedelta(days=lead)
            days = pd.date_range(issue - pd.Timedelta(days=75), issue + pd.Timedelta(days=6))
            future = days >= issue
            fc_districts = as_issued(forecast, issue, ids)
            fc_cells = as_issued(forecast, issue, cell_ids)

            results = {}
            for version in ("real forecast", "perfect forecast"):
                daily = {name: table.reindex(days).copy() for name, table in observed.items()}
                up_rain = cell_obs["rain_mm"].reindex(days).copy()
                if version == "real forecast":
                    daily["rain"].loc[future] = fc_districts.to_numpy()
                    up_rain.loc[future] = fc_cells.to_numpy()
                daily["up_rain"] = features.upstream_average(up_rain, links, ids)
                daily["up_snow"] = features.upstream_average(cell_obs["snow_mm"].reindex(days), links, ids)
                daily["up_temp"] = features.upstream_average(cell_obs["temp_c"].reindex(days), links, ids)
                f = features.weather_features(daily, districts, static)
                rows = features.to_rows(f, [issue])
                rows = rows[rows["district_id"].isin(judged["district_id"])]
                rows = rows.merge(static[["district_id", *features.STATIC_FEATURES]], on="district_id")
                rows["probability"] = model.predict(models, rows[info["features"]])
                results[version] = rows.set_index("district_id")

            real, perfect = results["real forecast"], results["perfect forecast"]
            for d in judged["district_id"]:
                records.append({
                    "event": event, "start_date": start.date(), "lead_days": lead,
                    "district_id": d, "flooded": d in set(flooded["district_id"]),
                    "probability": real.at[d, "probability"],
                    "probability_perfect": perfect.at[d, "probability"],
                    "rain_next_7d_forecast": real.at[d, "rain_next_7d"],
                    "rain_next_7d_actual": perfect.at[d, "rain_next_7d"],
                    "up_rain_next_7d_forecast": real.at[d, "up_rain_next_7d"],
                })

    detail = pd.DataFrame(records).merge(districts[["district_id", "district", "state"]],
                                         on="district_id")

    def level(p):
        for name in ("severe", "warning", "watch"):
            if p >= levels[name]:
                return name.capitalize()
        return "Low"

    detail["risk_level"] = detail["probability"].map(level)
    detail["risk_level_perfect"] = detail["probability_perfect"].map(level)
    detail["warning"] = detail["risk_level"].isin(["Warning", "Severe"])
    detail["watch"] = detail["risk_level"] != "Low"
    detail["warning_perfect"] = detail["risk_level_perfect"].isin(["Warning", "Severe"])
    detail["rule_alert"] = detail["rain_next_7d_forecast"] >= info["rule_threshold_mm"]
    detail.to_csv(config.OUTPUTS / "09_real_forecast_by_district.csv", index=False)

    # ---- Summaries ----------------------------------------------------------
    def summarise(group):
        hit = group[group["flooded"]]
        other = group[~group["flooded"]]
        return pd.Series({
            "flooded districts": len(hit),
            "AI warned (real forecast)": int(hit["warning"].sum()),
            "AI watch or higher (real forecast)": int(hit["watch"].sum()),
            "AI warned (perfect forecast)": int(hit["warning_perfect"].sum()),
            "rain rule alerted (real forecast)": int(hit["rule_alert"].sum()),
            "other districts in the state warned": f"{int(other['warning'].sum())}/{len(other)}",
        })

    by_event = (detail.groupby(["event", "start_date", "lead_days"]).apply(summarise)
                .reset_index())
    by_event.to_csv(config.OUTPUTS / "09_real_forecast_summary.csv", index=False)

    flooded_rows = detail[detail["flooded"]]
    overall = flooded_rows.groupby("lead_days").agg(
        flooded_districts=("district_id", "size"),
        ai_warning=("warning", "mean"), ai_watch=("watch", "mean"),
        ai_warning_perfect=("warning_perfect", "mean"), rain_rule=("rule_alert", "mean"))
    others = detail[~detail["flooded"]].groupby("lead_days")["warning"].mean()
    overall["other_districts_warned"] = others
    overall = (overall * [1, 100, 100, 100, 100, 100]).round(0)
    overall.to_csv(config.OUTPUTS / "09_real_forecast_overall.csv")

    print("\n=== Share of flooded districts the AI flagged, by days of warning ===")
    print(overall.rename(columns={
        "flooded_districts": "flooded districts", "ai_warning": "AI Warning+ %",
        "ai_watch": "AI Watch+ %", "ai_warning_perfect": "AI Warning+ % (perfect fc)",
        "rain_rule": "rain rule %", "other_districts_warned": "other districts warned %"})
        .to_string())
    print("\n=== By flood, 3 days before it started ===")
    print(by_event[by_event["lead_days"] == 3].drop(columns=["lead_days"]).to_string(index=False))
    print("\nSaved outputs/09_real_forecast_*.csv")


if __name__ == "__main__":
    main()
