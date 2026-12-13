"""
Helpers that measure HOW SURE the AI is, used by the live forecast (step 8).
You don't run this file directly.

Real flood-warning systems don't just say "flood" or "no flood". They run
many versions of the forecast and report how often a flood comes up, and how
far the answers spread. We do the same:

  - weather scenarios: 31 versions of the rain forecast (an "ensemble")
  - model versions:    several AI models trained on different years
  - every scenario x every model gives one answer, so for each district we
    get a spread of answers instead of a single number.
"""

import numpy as np
import pandas as pd

LEVELS = ["Low", "Watch", "Warning", "Severe"]


def level_of(scores, levels: dict) -> np.ndarray:
    """Risk level for each score, using the alert thresholds from step 7."""
    scores = np.asarray(scores)
    out = np.full(scores.shape, "Low", dtype=object)
    out[scores >= levels["watch"]] = "Watch"
    out[scores >= levels["warning"]] = "Warning"
    out[scores >= levels["severe"]] = "Severe"
    return out


def summarise(cube: np.ndarray, central: np.ndarray, levels: dict) -> pd.DataFrame:
    """Summarise all the answers for each district.

    cube:    AI scores with shape (weather scenarios, models, districts)
    central: the main forecast's score per district (models averaged)
    """
    every = cube.reshape(-1, cube.shape[-1])  # one row per scenario x model
    low, middle, high = np.percentile(every, [10, 50, 90], axis=0)
    level = level_of(every, levels)
    out = pd.DataFrame({"score_p10": low, "score_p50": middle, "score_p90": high})
    for name in LEVELS:
        out[f"share_{name.lower()}"] = (level == name).mean(axis=0)
    out["share_warning_plus"] = out["share_warning"] + out["share_severe"]
    # How many of the answers land on the same level as the main forecast?
    out["agreement"] = (level == level_of(central, levels)[None, :]).mean(axis=0)
    # Spread caused by the weather alone (models averaged first), and by the
    # models alone (weather scenarios averaged first)
    weather = cube.mean(axis=1)
    models = cube.mean(axis=0)
    out["weather_spread"] = np.percentile(weather, 90, axis=0) - np.percentile(weather, 10, axis=0)
    out["model_spread"] = np.percentile(models, 90, axis=0) - np.percentile(models, 10, axis=0)
    return out


def data_checks(power_rain: pd.DataFrame, forecast_rain: pd.DataFrame,
                power_soil: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Look for missing, delayed or suspicious data, district by district.

    power_rain / forecast_rain: daily rain already fallen, from NASA POWER and
    from Open-Meteo, as wide tables (days x districts). Both are estimates of
    the same thing, so if they disagree a lot, the true rain is uncertain.
    """
    past = power_rain.index < today
    nasa, other = power_rain[past], forecast_rain.reindex(power_rain.index)[past]
    rows = []
    for d in power_rain.columns:
        notes = []
        n, o = nasa[d], other[d]
        recent_nasa = n.dropna()
        if recent_nasa.empty:
            notes.append("no NASA data, so rain comes from the forecast model only")
        else:
            delay = (today - recent_nasa.index.max()).days
            if delay > 10:
                notes.append(f"NASA data is {delay} days old")
        both = n.notna() & o.notna()
        if both.sum() >= 3:  # days where both sources have a value
            a, b = n[both].sum(), o[both].sum()
            if abs(a - b) > max(20, 0.5 * max(a, b)):
                notes.append(f"the two rain sources disagree ({a:.0f} vs {b:.0f} mm on "
                             f"{int(both.sum())} recent days)")
        values = pd.concat([n, o]).dropna()
        if ((values < 0) | (values > 500)).any():
            notes.append("impossible rain values were found and ignored")
        soil = power_soil[d].dropna()
        if soil.empty or (today - soil.index.max()).days > 12:
            notes.append("soil wetness data is missing or old")
        rows.append({"district_id": d, "data_quality": "Check" if notes else "Good",
                     "data_notes": "; ".join(notes)})
    return pd.DataFrame(rows)


def never_seen(rain_high: pd.Series, up_high: pd.Series, static: pd.DataFrame) -> pd.DataFrame:
    """Flag districts where the wettest weather scenarios bring more rain in a
    week than anything in the 2000-2019 training years. The AI has never seen
    that, so it may underestimate the danger (climate is changing)."""
    limits = static.set_index("district_id").reindex(rain_high.index)
    local = rain_high > limits["rain_7d_max_train"]
    upstream = up_high > limits["up_rain_7d_max_train"]
    notes = np.where(local, "rain here could beat the heaviest week on record (2000-2019)",
                     np.where(upstream, "rain upstream could beat the heaviest week on record "
                                        "(2000-2019)", ""))
    return pd.DataFrame({"district_id": rain_high.index.to_numpy(),
                         "never_seen": (local | upstream).to_numpy(),
                         "never_seen_note": notes})


def confidence(row) -> tuple[str, str]:
    """High / Medium / Low confidence in a district's risk level, and why."""
    if getattr(row, "never_seen", False):
        return "Low", f"Unprecedented: {row.never_seen_note}. The AI may underestimate the risk."
    agreement = row.agreement
    if pd.isna(agreement):
        return "Unknown", "The weather scenarios weren't available this time."
    share = f"{100 * agreement:.0f}% of weather scenarios and models give the same level"
    if row.data_quality != "Good":
        level = "Medium" if agreement >= 0.8 else "Low"
        return level, f"{share}, but the data needs checking: {row.data_notes}."
    if agreement >= 0.8:
        return "High", f"{share}."
    if agreement >= 0.5:
        return "Medium", f"{share}: the weather forecasts are split."
    return "Low", f"Only {share}: the weather forecasts disagree a lot."
