"""
STEP 6: Build the training table.

We pretend to stand at a past date (every 7 days from 2000 to 2023), look at
what we would have known on that day (rain so far, rain upstream, soil
wetness, the rain forecast, the landscape), and write down whether a flood
actually STARTED in that district during the next 7 days.

Each row = one district on one date. That's about 870,000 examples for the
AI to learn from.

Note: for past dates we use the rain that actually fell in the next 7 days
as the "forecast". A real forecast is less accurate than that, so real-world
accuracy will be a bit lower than the test scores. Say this in the pitch.

Run:  python src/06_build_dataset.py
"""

import pandas as pd

import config
import features

TRAIN_YEARS = list(range(2000, 2020))  # must match TRAIN in 07_train.py
FIRST_DATE = "2000-03-06"              # need ~60 days of weather before the first date
LAST_LABEL_DATE = "2023-12-25"         # the flood inventory ends in 2023


def load_daily(districts: pd.DataFrame) -> dict:
    """All the daily weather as wide tables (one row per day, one column per
    district), including averages over each district's upstream area."""
    ids = districts["district_id"]
    weather = pd.read_parquet(config.PROCESSED / "weather.parquet")
    daily = {name: weather.pivot(index="date", columns="district_id", values=col)
                          .reindex(columns=ids).asfreq("D")
             for name, col in [("rain", "rain_mm"), ("soil_top", "soil_top"),
                               ("soil_root", "soil_root"), ("temp", "temp_c")]}

    cells = pd.read_parquet(config.PROCESSED / "cell_weather.parquet")
    links = pd.read_csv(config.PROCESSED / "upstream_cells.csv")
    for name, col in [("up_rain", "rain_mm"), ("up_snow", "snow_mm"), ("up_temp", "temp_c")]:
        table = cells.pivot(index="date", columns="cell", values=col).reindex(daily["rain"].index)
        daily[name] = features.upstream_average(table, links, ids)
    return daily


def build_static(daily: dict, floods: pd.DataFrame) -> pd.DataFrame:
    """One row per district: landscape, river catchment, normal rainfall,
    how extreme rain gets there, and how often it flooded. Only the training
    years are used, so the test years stay truly unseen."""
    static = (pd.read_csv(config.PROCESSED / "land_features.csv")
              .merge(pd.read_csv(config.PROCESSED / "catchments.csv"), on="district_id"))
    in_train = daily["rain"].index.year.isin(TRAIN_YEARS)
    train_rain, train_up = daily["rain"][in_train], daily["up_rain"][in_train]

    static["annual_rain_normal"] = static["district_id"].map(
        train_rain.sum() / len(TRAIN_YEARS)).round(0)
    static = (static.merge(features.rain_extremes(train_rain), left_on="district_id", right_index=True)
                    .merge(features.rain_extremes(train_up, "up_rain"), left_on="district_id",
                           right_index=True))
    # The heaviest week ever seen in training, here and upstream. Not a model
    # input: step 8 uses it to warn when forecasts go beyond anything the AI
    # has learned from ("never seen before").
    static["rain_7d_max_train"] = static["district_id"].map(
        train_rain.rolling(7).sum().max()).round(1)
    static["up_rain_7d_max_train"] = static["district_id"].map(
        train_up.rolling(7).sum().max()).round(1)

    train_floods = floods[floods["year"].isin(TRAIN_YEARS)]
    static["past_floods_per_year"] = static["district_id"].map(
        train_floods.groupby("district_id").size() / len(TRAIN_YEARS)).fillna(0).round(3)
    return static


def main():
    districts = pd.read_csv(config.PROCESSED / "districts.csv")
    ids = districts["district_id"]
    floods = pd.read_csv(config.PROCESSED / "flood_events.csv", parse_dates=["start", "end"])
    floods["year"] = floods["start"].dt.year

    print("Loading weather and averaging it over each district's upstream area ...")
    daily = load_daily(districts)
    # Training only needs data up to the end of the flood records; using
    # 32-bit numbers halves the memory needed
    daily = {name: table.loc[:"2024-01-01"].astype("float32") for name, table in daily.items()}
    static = build_static(daily, floods)
    static.to_csv(config.PROCESSED / "static_features.csv", index=False)

    # ---- Weather features for every day, then keep one day per week ---------
    print("Calculating features ...")
    weather_wide = features.weather_features(daily, districts, static)
    dates = pd.date_range(FIRST_DATE, LAST_LABEL_DATE, freq="7D")
    rows = features.to_rows(weather_wide, dates)

    # ---- Label: did a flood START in this district within the next 7 days? ----
    starts = pd.DataFrame(0, index=daily["rain"].index, columns=ids)
    for d, start in zip(floods["district_id"], floods["start"]):
        if start in starts.index:
            starts.at[start, d] = 1
    next_week = starts[::-1].rolling(7, min_periods=1).max()[::-1]
    labels = next_week.loc[dates].stack().rename("flood_next_7d").reset_index()
    labels.columns = ["date", "district_id", "flood_next_7d"]

    data = (rows.merge(labels, on=["date", "district_id"])
            .merge(static[["district_id", *features.STATIC_FEATURES]], on="district_id"))

    # ---- Avoid "peeking at the answers" -------------------------------------
    # For a training row in, say, 2010, "past floods per year" must not count
    # the 2010 floods, or the model learns to read the answer from it.
    # So for training rows we leave that row's own year out.
    train_floods = floods[floods["year"].isin(TRAIN_YEARS)]
    data["year"] = data["date"].dt.year
    own = train_floods.groupby(["district_id", "year"]).size().rename("own_year").reset_index()
    data = data.merge(own, on=["district_id", "year"], how="left")
    data["own_year"] = data["own_year"].fillna(0)
    total = data["district_id"].map(train_floods.groupby("district_id").size()).fillna(0)
    in_train = data["year"].isin(TRAIN_YEARS)
    data.loc[in_train, "past_floods_per_year"] = (
        (total - data["own_year"])[in_train] / (len(TRAIN_YEARS) - 1))
    data = data.drop(columns=["year", "own_year"])

    data = data.dropna(subset=["rain_60d", "rain_next_7d"])
    data["flood_next_7d"] = data["flood_next_7d"].astype(int)
    data.to_parquet(config.PROCESSED / "dataset.parquet", index=False)

    print(f"Saved {len(data):,} rows x {len(features.ALL_FEATURES)} features "
          "to data/processed/dataset.parquet")
    print(f"Rows where a flood started in the next 7 days: {data['flood_next_7d'].sum():,} "
          f"({100 * data['flood_next_7d'].mean():.2f}%)")
    print("\nSanity check: average values, flood weeks vs normal weeks:")
    print(data.groupby("flood_next_7d")[["rain_next_7d", "up_rain_next_7d",
                                         "up_rain_next_7d_vs_extreme", "soil_root"]]
          .mean().round(2).to_string())


if __name__ == "__main__":
    main()
