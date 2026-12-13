"""
The model's inputs ("features"), calculated the same way for training
(step 6) and for live predictions (step 8). You don't run this file directly.

Everything works on "wide" tables: one row per day, one column per district.
A feature's value on date t only uses weather up to the day BEFORE t, plus
the rain forecast for the 7 days starting at t.
"""

import numpy as np
import pandas as pd

# The inputs the model sees, in plain English:
WEATHER_FEATURES = {
    "rain_1d": "rain yesterday (mm)",
    "rain_3d": "rain over the last 3 days",
    "rain_7d": "rain over the last 7 days",
    "rain_14d": "rain over the last 14 days",
    "rain_30d": "rain over the last 30 days",
    "rain_60d": "rain over the last 60 days",
    "rain_max_1d_7d": "heaviest single day of rain in the last 7 days",
    "soil_top": "how soaked the surface soil is (0-1)",
    "soil_root": "how soaked the soil is down to ~1 m (0-1)",
    "rain_next_3d": "rain forecast for the next 3 days",
    "rain_next_7d": "rain forecast for the next 7 days",
    "rain_next_max_1d": "heaviest single day in the 7-day forecast",
    # Rain in the surrounding region
    "region_rain_7d": "rain in the last 7 days within 150 km",
    "region_rain_30d": "rain in the last 30 days within 150 km",
    "region_rain_next_7d": "7-day forecast within 150 km",
    "region300_rain_7d": "rain in the last 7 days within 300 km",
    "region300_rain_30d": "rain in the last 30 days within 300 km",
    "region300_rain_next_7d": "7-day forecast within 300 km",
    # Rain UPSTREAM: everywhere that drains into this district's main river,
    # including Nepal, Tibet and Bhutan
    "up_rain_7d": "rain upstream in the last 7 days",
    "up_rain_30d": "rain upstream in the last 30 days",
    "up_rain_next_7d": "rain forecast upstream, next 7 days",
    "up_rain_30d_vs_extreme": "upstream rain (30 days) vs its wettest months",
    "up_rain_next_7d_vs_extreme": "upstream forecast vs its wettest weeks",
    "up_snow_60d": "snow fallen upstream in the last 60 days (can melt)",
    "up_temp_7d": "temperature upstream, last 7 days (snowmelt)",
    "temp_7d": "temperature here, last 7 days",
    # How unusual the rain is FOR THIS PLACE (100 mm floods Rajasthan, not Kerala)
    "rain_7d_vs_normal": "last 7 days' rain vs a normal week here",
    "rain_next_7d_vs_normal": "next 7 days' forecast vs a normal week here",
    "rain_7d_vs_extreme": "last 7 days' rain vs this district's wettest weeks",
    "rain_30d_vs_extreme": "last 30 days' rain vs this district's wettest months",
    "rain_next_7d_vs_extreme": "7-day forecast vs this district's wettest weeks",
    "rain_next_max_1d_vs_extreme": "heaviest forecast day vs this district's wettest days",
    "region_rain_next_7d_vs_extreme": "regional forecast vs this district's wettest weeks",
    "doy_sin": "time of year (part 1)",
    "doy_cos": "time of year (part 2)",
}
STATIC_FEATURES = {
    "elev_mean": "average height above sea level",
    "slope_mean": "average steepness",
    "flat_frac": "share of nearly flat land",
    "low_land_frac": "share of low land where water collects",
    "river_km": "length of major rivers in the district",
    "near_river_frac": "share of land within 10 km of a major river",
    "river_size": "size of the biggest river (0-10)",
    "catchment_km2": "area draining into the district's main river",
    "catchment_outside_india": "share of that area outside India",
    "annual_rain_normal": "normal rain in a year (mm)",
    "past_floods_per_year": "how often this district flooded in the past",
}
ALL_FEATURES = list(WEATHER_FEATURES) + list(STATIC_FEATURES)
DESCRIPTIONS = {**WEATHER_FEATURES, **STATIC_FEATURES}

# Inputs grouped by where their uncertainty comes from. Used for sensitivity
# analysis ("what if the rain forecast is 20% too high?") and the app's
# "What if?" panel. Each group lists every column that changes together.
INPUT_GROUPS = {
    "rain forecast": {  # forecast errors are similar across a whole region
        "label": "Rain forecast (district and region)",
        "columns": ["rain_next_3d", "rain_next_7d", "rain_next_max_1d", "rain_next_7d_vs_normal",
                    "rain_next_7d_vs_extreme", "rain_next_max_1d_vs_extreme",
                    "region_rain_next_7d", "region300_rain_next_7d",
                    "region_rain_next_7d_vs_extreme"]},
    "upstream forecast": {
        "label": "Rain forecast upstream",
        "columns": ["up_rain_next_7d", "up_rain_next_7d_vs_extreme"]},
    "past rain": {  # measured rain can be wrong too (satellite and model errors)
        "label": "Rain already fallen (measured)",
        "columns": ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "rain_60d",
                    "rain_max_1d_7d", "region_rain_7d", "region_rain_30d", "region300_rain_7d",
                    "region300_rain_30d", "rain_7d_vs_normal", "rain_7d_vs_extreme",
                    "rain_30d_vs_extreme", "up_rain_7d", "up_rain_30d", "up_rain_30d_vs_extreme"]},
    "soil": {
        "label": "Soil wetness",
        "columns": ["soil_top", "soil_root"]},
    "landscape": {  # elevation maps and river maps have errors
        "label": "Landscape data (height, slope, rivers)",
        "columns": ["elev_mean", "slope_mean", "flat_frac", "low_land_frac", "river_km",
                    "near_river_frac", "catchment_km2"]},
    "flood history": {  # many floods were never recorded
        "label": "Past flood records",
        "columns": ["past_floods_per_year"]},
}
# Columns that are shares (0 to 1) and must stay in that range
_SHARES = {"soil_top", "soil_root", "flat_frac", "low_land_frac", "near_river_frac",
           "catchment_outside_india"}


def perturb(rows: pd.DataFrame, group: str, factor: float) -> pd.DataFrame:
    """A copy of `rows` with one group of inputs multiplied by `factor`
    (1.2 = 20% higher, 0.5 = half). Shares stay between 0 and 1."""
    changed = rows.copy()
    for column in INPUT_GROUPS[group]["columns"]:
        changed[column] = changed[column] * factor
        if column in _SHARES:
            changed[column] = changed[column].clip(0, 1)
    return changed


def neighbour_weights(districts: pd.DataFrame, radius_km: float) -> np.ndarray:
    """A table saying which districts are within `radius_km` of each other.
    Row i has equal weights for every district near district i (incl. itself)."""
    lat = np.radians(districts["lat"].to_numpy())
    lon = np.radians(districts["lon"].to_numpy())
    # Distance between every pair of district centres (haversine formula)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    km = 6371 * 2 * np.arcsin(np.sqrt(a))
    near = (km <= radius_km).astype(float)
    return near / near.sum(axis=1, keepdims=True)


def upstream_average(cell_table: pd.DataFrame, links: pd.DataFrame, district_ids) -> pd.DataFrame:
    """Average a daily table of grid cells (one column per cell) over each
    district's upstream area. `links` lists (district_id, cell) pairs."""
    col = {c: j for j, c in enumerate(cell_table.columns)}
    row = {d: i for i, d in enumerate(district_ids)}
    weights = np.zeros((len(row), len(col)))
    for d, c in zip(links["district_id"], links["cell"]):
        if d in row and c in col:
            weights[row[d], col[c]] = 1.0
    values = cell_table.to_numpy()
    has_value = ~np.isnan(values)
    total = np.nan_to_num(values) @ weights.T
    count = has_value.astype(float) @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
    return pd.DataFrame(mean, index=cell_table.index, columns=list(district_ids))


def _future_sum(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Sum of the value from day t to day t+days-1."""
    return df[::-1].rolling(days, min_periods=days).sum()[::-1]


def _past(df: pd.DataFrame, days: int, how: str = "sum") -> pd.DataFrame:
    """Total (or mean/max) over the `days` days before day t."""
    rolling = df.shift(1).rolling(days, min_periods=days)
    return getattr(rolling, how)()


def _regional(df: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """Average over nearby districts, skipping any that have no data."""
    values = df.to_numpy()
    has_value = ~np.isnan(values)
    total = np.nan_to_num(values) @ weights.T
    share = has_value.astype(float) @ weights.T  # share of neighbours with data
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(share > 0, total / share, np.nan)
    return pd.DataFrame(mean, index=df.index, columns=df.columns).where(df.notna())


def weather_features(daily: dict, districts: pd.DataFrame, static: pd.DataFrame) -> dict:
    """Return {feature name: wide table} for every weather feature.

    daily: wide daily tables with keys rain, soil_top, soil_root, temp
           (per district) and up_rain, up_snow, up_temp (upstream averages).
    districts: in the same order as the table columns.
    static: one row per district with annual_rain_normal and the *_p99 columns.
    """
    rain = daily["rain"]
    static = static.set_index("district_id").reindex(rain.columns)
    f = {
        "rain_1d": rain.shift(1),
        "rain_3d": _past(rain, 3),
        "rain_7d": _past(rain, 7),
        "rain_14d": _past(rain, 14),
        "rain_30d": _past(rain, 30),
        "rain_60d": _past(rain, 60),
        "rain_max_1d_7d": _past(rain, 7, "max"),
        "soil_top": daily["soil_top"].shift(1).ffill(limit=10),
        "soil_root": daily["soil_root"].shift(1).ffill(limit=10),
        "rain_next_3d": _future_sum(rain, 3),
        "rain_next_7d": _future_sum(rain, 7),
        "rain_next_max_1d": rain[::-1].rolling(7, min_periods=7).max()[::-1],
        "up_rain_7d": _past(daily["up_rain"], 7),
        "up_rain_30d": _past(daily["up_rain"], 30),
        "up_rain_next_7d": _future_sum(daily["up_rain"], 7),
        "up_snow_60d": daily["up_snow"].shift(1).rolling(60, min_periods=30).sum(),
        "up_temp_7d": daily["up_temp"].shift(1).rolling(7, min_periods=3).mean(),
        "temp_7d": daily["temp"].shift(1).rolling(7, min_periods=3).mean(),
    }
    for name, radius in (("region", 150), ("region300", 300)):
        weights = neighbour_weights(districts, radius)
        f[f"{name}_rain_7d"] = _regional(f["rain_7d"], weights)
        f[f"{name}_rain_30d"] = _regional(f["rain_30d"], weights)
        f[f"{name}_rain_next_7d"] = _regional(f["rain_next_7d"], weights)

    normal_week = (static["annual_rain_normal"] / 52).clip(lower=1)
    week_p99 = static["rain_7d_p99"].clip(lower=1)
    f["rain_7d_vs_normal"] = f["rain_7d"] / normal_week
    f["rain_next_7d_vs_normal"] = f["rain_next_7d"] / normal_week
    f["rain_7d_vs_extreme"] = f["rain_7d"] / week_p99
    f["rain_30d_vs_extreme"] = f["rain_30d"] / static["rain_30d_p99"].clip(lower=1)
    f["rain_next_7d_vs_extreme"] = f["rain_next_7d"] / week_p99
    f["rain_next_max_1d_vs_extreme"] = f["rain_next_max_1d"] / static["rain_1d_p999"].clip(lower=1)
    f["region_rain_next_7d_vs_extreme"] = f["region_rain_next_7d"] / week_p99
    f["up_rain_30d_vs_extreme"] = f["up_rain_30d"] / static["up_rain_30d_p99"].clip(lower=1)
    f["up_rain_next_7d_vs_extreme"] = f["up_rain_next_7d"] / static["up_rain_7d_p99"].clip(lower=1)

    day_of_year = rain.index.dayofyear.to_numpy()[:, None] * np.ones((1, rain.shape[1]))
    f["doy_sin"] = pd.DataFrame(np.sin(2 * np.pi * day_of_year / 365.25), rain.index, rain.columns)
    f["doy_cos"] = pd.DataFrame(np.cos(2 * np.pi * day_of_year / 365.25), rain.index, rain.columns)
    return f


def rain_extremes(rain: pd.DataFrame, prefix: str = "rain") -> pd.DataFrame:
    """For each district: how much rain falls in its wettest 1% of weeks and
    months, and its wettest 0.1% of days. Used to judge how unusual rain is."""
    return pd.DataFrame({
        f"{prefix}_7d_p99": rain.rolling(7).sum().quantile(0.99),
        f"{prefix}_30d_p99": rain.rolling(30).sum().quantile(0.99),
        f"{prefix}_1d_p999": rain.quantile(0.999),
    }).round(1)


def to_rows(wide: dict, dates) -> pd.DataFrame:
    """Turn {feature: wide table} into one row per (date, district)."""
    columns = {}
    for name, table in wide.items():
        columns[name] = table.loc[dates].stack(future_stack=True)
    rows = pd.DataFrame(columns)
    rows.index.names = ["date", "district_id"]
    return rows.reset_index()
