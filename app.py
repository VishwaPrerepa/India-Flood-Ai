"""
The web app: an interactive flood-risk map of India.

Start it with:
    .venv/bin/streamlit run app.py
Your browser opens at http://localhost:8501

Tabs:
  1. This week:           live flood risk for every district over the next 7 days
  2. How sure is it?:     confidence, uncertainty and what the forecast depends on
  3. Replay 2022-2023:    what the AI predicted vs the floods that happened
  4. Real 2024-25 floods: tested with the forecasts that existed at the time
  5. Satellite check:     real Sentinel-1 radar images of floods
  6. How it works:        data, model and honest results (for the judges)
"""

import datetime as dt
import json
import os
import sys
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from alerts import LANGUAGE_OPTIONS, alert_message

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config  # noqa: E402  (where the data, models and outputs live)
import features  # noqa: E402  (the same input groups used in training)
import model  # noqa: E402  (to re-run the AI for "What if?")
import refresh  # noqa: E402  (update the forecast with one click)

PROCESSED, OUTPUTS, MODELS = config.PROCESSED, config.OUTPUTS, config.MODELS
DESKTOP_APP = os.environ.get("FLOOD_AI_DESKTOP") == "1"  # running as the Windows/Linux app

LEVEL_COLOURS = {"Low": "#2f9e44", "Watch": "#f2c94c", "Warning": "#f08c00", "Severe": "#c92a2a"}
LEVEL_MEANING = {
    "Low": "No special action needed.",
    "Watch": "Flooding is possible. Stay informed.",
    "Warning": "Flooding is likely. Prepare to move people and belongings.",
    "Severe": "High chance of flooding. Act now.",
}
CONFIDENCE_COLOURS = {"High": "#1971c2", "Medium": "#74c0fc", "Low": "#f76707",
                      "Unknown": "#adb5bd"}
CONFIDENCE_MEANING = {
    "High": "the weather versions and AI models mostly agree",
    "Medium": "they are split, so the level could change",
    "Low": "they disagree a lot, the data has problems, or the rain is beyond past records",
    "Unknown": "no weather versions this run",
}
st.set_page_config(page_title="India Flood Risk AI", page_icon="🌊", layout="wide")


# ---- Load data (cached, so it only happens once) -----------------------------
@st.cache_data
def load_districts():
    shapes = gpd.read_file(PROCESSED / "districts.geojson")
    shapes["geometry"] = shapes.geometry.simplify(0.01, preserve_topology=True)
    return shapes


@st.cache_data
def load_static():
    return pd.read_csv(PROCESSED / "static_features.csv")


@st.cache_data
def load_model_info():
    return json.loads((MODELS / "model_info.json").read_text())


@st.cache_resource
def load_models():
    return model.load()[0]


@st.cache_data
def load_live():
    path = OUTPUTS / "predictions_latest.csv"
    if not path.exists():
        return None, None
    rain = pd.read_csv(OUTPUTS / "forecast_rain_latest.csv", index_col=0)
    return pd.read_csv(path), rain


@st.cache_data
def load_live_features():
    path = OUTPUTS / "live_features.parquet"
    return pd.read_parquet(path).set_index("district_id") if path.exists() else None


@st.cache_data
def load_history():
    path = OUTPUTS / "prediction_history.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def load_run_info():
    path = OUTPUTS / "run_info.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data
def load_replay():
    replay = pd.read_parquet(OUTPUTS / "replay_2022_2023.parquet")
    if "reasons" not in replay:
        replay["reasons"] = ""
    return replay


@st.cache_data
def load_real_test():
    path = OUTPUTS / "09_real_forecast_by_district.csv"
    if not path.exists():
        return None, None, None
    return (pd.read_csv(path), pd.read_csv(OUTPUTS / "09_real_forecast_summary.csv"),
            pd.read_csv(config.MANUAL / "floods_2024_2025.csv"))


@st.cache_data
def load_satellite():
    path = OUTPUTS / "satellite" / "flooded_area_by_district.csv"
    return pd.read_csv(path) if path.exists() else None


# ---- Small helpers -----------------------------------------------------------
def risk_level(score: float, levels: dict) -> str:
    for level in ("severe", "warning", "watch"):
        if score >= levels[level]:
            return level.capitalize()
    return "Low"


def chance(scores):
    """The AI's scores as honest probabilities (calibrated in step 7)."""
    return model.calibrate(scores, info)


def pct(x) -> str:
    return "-" if pd.isna(x) else f"{100 * x:.1f}%"


def people(n: float) -> str:
    """12345678 -> '12.3 million'"""
    if n >= 1e6:
        return f"{n / 1e6:.1f} million"
    return f"{n:,.0f}"


def reasons_list(reasons: str) -> str:
    if not isinstance(reasons, str) or not reasons:
        return "_No strong reasons: risk is low._"
    return "\n".join(f"- {r}" for r in reasons.split("; "))


def draw_map(table: pd.DataFrame, key: str, focus_state, flood_markers=None,
             colour_by: str = "risk_level"):
    """Colour each district by risk level (or by confidence). `focus_state` is
    "All India", one state, or a list of states to zoom to. Returns the
    clicked district_id."""
    wanted = ["district_id", "risk_level", "probability", "times_normal", "rain_next_7d",
              "chance_low", "chance_high", "confidence"]
    shapes = load_districts().merge(table[[c for c in wanted if c in table]],
                                    on="district_id", how="left")
    shapes["risk_level"] = shapes["risk_level"].fillna("No data")
    shapes["chance"] = [pct(c) for c in chance(shapes["probability"])]
    shapes["times_normal"] = shapes["times_normal"].round(1).astype(str) + "x"
    shapes["rain"] = shapes["rain_next_7d"].round(0).astype("Int64").astype(str) + " mm"
    fields = ["district", "state", "risk_level", "chance"]
    aliases = ["District", "State", "Risk", "Chance a flood starts"]
    if "chance_low" in shapes:
        shapes["likely"] = [f"{pct(lo)} to {pct(hi)}" for lo, hi in
                            zip(shapes["chance_low"], shapes["chance_high"])]
        fields.append("likely"); aliases.append("Likely range")
    if "confidence" in shapes:
        shapes["confidence"] = shapes["confidence"].fillna("Unknown")
        fields.append("confidence"); aliases.append("Confidence")
    fields += ["times_normal", "rain"]
    aliases += ["Compared with usual", "Rain in next 7 days"]
    colours = CONFIDENCE_COLOURS if colour_by == "confidence" else LEVEL_COLOURS

    m = folium.Map(location=[22.5, 82.5], zoom_start=5, tiles="OpenStreetMap")
    if focus_state != "All India":
        states = [focus_state] if isinstance(focus_state, str) else list(focus_state)
        minx, miny, maxx, maxy = shapes[shapes["state"].isin(states)].total_bounds
        m.fit_bounds([[miny, minx], [maxy, maxx]])
    folium.GeoJson(
        shapes[["district_id", *fields, "geometry"]].to_json(),
        style_function=lambda f: {
            "fillColor": colours.get(f["properties"][colour_by], "#dee2e6"),
            "color": "white", "weight": 0.4, "fillOpacity": 0.75},
        highlight_function=lambda f: {"weight": 2.5, "color": "#1f2937"},
        tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases),
    ).add_to(m)

    if flood_markers is not None:  # replay: show where floods really started
        for row in flood_markers.itertuples():
            folium.CircleMarker(
                [row.lat, row.lon], radius=5, color="#1c3d8f", weight=2,
                fill=True, fill_color="#4dabf7", fill_opacity=0.9,
                tooltip=f"Real flood: {row.district}, {row.state}").add_to(m)

    result = st_folium(m, height=620, use_container_width=True, key=f"{key}_{focus_state}",
                       returned_objects=["last_active_drawing"])
    clicked = (result or {}).get("last_active_drawing") or {}
    return clicked.get("properties", {}).get("district_id")


def legend(colours=LEVEL_COLOURS, meanings=LEVEL_MEANING):
    cols = st.columns(len(colours))
    for col, (level, colour) in zip(cols, colours.items()):
        col.markdown(
            f"<span style='display:inline-block;width:14px;height:14px;background:{colour};"
            f"border-radius:3px;margin-right:6px;vertical-align:middle'></span>"
            f"**{level}**: {meanings[level]}", unsafe_allow_html=True)


def scenario_bar(row):
    """One bar split into the share of weather versions x models at each level."""
    fig = go.Figure()
    for level, colour in LEVEL_COLOURS.items():
        share = row.get(f"share_{level.lower()}", 0) or 0
        fig.add_trace(go.Bar(x=[100 * share], y=[""], orientation="h", name=level,
                             marker_color=colour,
                             text=f"{level} {100 * share:.0f}%" if share >= 0.08 else "",
                             textposition="inside", insidetextanchor="middle",
                             hovertemplate=f"{level}: {100 * share:.0f}% of scenarios<extra></extra>"))
    fig.update_layout(barmode="stack", height=90, showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(range=[0, 100], visible=False))
    return fig


def freshness_note(run: dict) -> str:
    if not run:
        return ""
    versions = (f"{run['weather_versions']} versions of the weather forecast x "
                if run.get("weather_versions") else "")
    return (f"Updated {run['run_time']}. Uses NASA observations up to {run['nasa_data_until']} "
            f"(they arrive about 5 days late), the forecast model's analysis for the last "
            f"{run['days_from_forecast_model']} days, and {versions}{run['ai_models']} AI models. "
            "Each refresh folds in the newest observations.")


def forecast_age_days(run: dict):
    try:
        made = dt.datetime.strptime(run["run_time"], "%Y-%m-%d %H:%M")
    except (KeyError, ValueError):
        return None
    return (dt.datetime.now() - made).days


@st.fragment(run_every=5)
def refresh_panel():
    """The 'Refresh the forecast' button and its progress (checked every 5 seconds)."""
    st.markdown("**This week's forecast**")
    job = refresh.status()
    if job["running"]:
        minutes = (dt.datetime.now().timestamp() - job["started"]) / 60
        st.info(f"Updating the forecast ({minutes:.0f} min so far). This usually takes 15-20 "
                "minutes the first time each day. You can keep using the map.")
        if job["log"]:
            st.code(job["log"], language=None)
        return
    if job["finished"] and st.session_state.get("refresh_shown") != job["started"]:
        st.session_state["refresh_shown"] = job["started"]
        if job["success"]:
            st.cache_data.clear()  # load the new forecast everywhere
            st.rerun()
    if job["finished"] and not job["success"]:
        st.error("The update didn't finish. Check your internet connection and try again.")
        if job["log"]:
            st.code(job["log"], language=None)
    age = forecast_age_days(load_run_info())
    if age is not None:
        st.caption(f"Last updated {'today' if age == 0 else f'{age} day(s) ago'}.")
    if st.button("Refresh the forecast now", type="primary",
                 help="Downloads the newest weather data and forecasts and runs the AI again."):
        refresh.start()
        st.rerun(scope="fragment")


# ---- Page --------------------------------------------------------------------
info = load_model_info()
levels, base_rate = info["alert_levels"], info["base_rate"]
static = load_static()
districts = load_districts().drop(columns="geometry")
run_info = load_run_info()

with st.sidebar:
    st.header("Settings")
    focus = st.selectbox("Focus on a state", ["All India", *sorted(districts["state"].unique())])
    language = st.radio("Alert language", LANGUAGE_OPTIONS)
    st.caption("State language = each district's alert in its own state's language "
               "(Assamese, Bengali, Odia, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, "
               "Punjabi). Translations are drafts: have a native speaker check them.")
    st.caption("Tip: click any district on the map to see why the AI rated it that way, how "
               "sure it is, and what would change its mind.")
    st.divider()
    refresh_panel()
    if DESKTOP_APP:
        st.divider()
        if st.button("Quit India Flood AI", help="Closes the app. It also closes by itself about "
                                                 "a minute after you close this browser tab."):
            st.success("Closing. You can close this browser tab now.")
            refresh.quit_soon()
    st.caption(f"India Flood AI {config.VERSION} · open source")

st.title("🌊 India Flood Risk AI")
st.caption("District-level flood early warning for the next 7 days, with an honest measure of "
           "how sure it is. Uses NASA satellite weather data, 31 versions of the weather "
           "forecast, rain upstream in Nepal, Tibet and Bhutan, satellite elevation maps, and 24 "
           "years of recorded floods.")

tab_live, tab_sure, tab_replay, tab_real, tab_sat, tab_about = st.tabs(
    ["This week", "How sure is it?", "Replay 2022-2023", "Real 2024-25 floods", "Satellite check",
     "How it works"])

live, forecast_rain = load_live()
if live is not None:
    live["times_normal"] = live["probability"] / base_rate
    if "chance" not in live:  # forecast made before uncertainty was added
        live["chance"] = chance(live["probability"])

# ---- Tab 1: live forecast ----------------------------------------------------
with tab_live:
    if live is None:
        st.warning("No forecast yet. Press **Refresh the forecast now** in the side panel.")
    else:
        shown = live if focus == "All India" else live[live["state"] == focus]
        st.subheader(f"Flood risk for {live['forecast_for'].iloc[0]}"
                     + ("" if focus == "All India" else f" · {focus}"))
        age = forecast_age_days(run_info)
        if age is not None and age >= 2:
            st.warning(f"This forecast is {age} days old. Press **Refresh the forecast now** in "
                       "the side panel to get this week's.")
        st.caption(freshness_note(run_info))
        counts = shown["risk_level"].value_counts()
        at_risk = shown[shown["risk_level"].isin(["Warning", "Severe"])]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Severe", int(counts.get("Severe", 0)), help=LEVEL_MEANING["Severe"])
        k2.metric("Warning", int(counts.get("Warning", 0)), help=LEVEL_MEANING["Warning"])
        k3.metric("Watch", int(counts.get("Watch", 0)), help=LEVEL_MEANING["Watch"])
        k4.metric("People in Warning/Severe districts", people(at_risk["population"].sum()))
        if "share_warning_plus" in shown:
            possible = shown[(shown["share_warning_plus"] >= 0.25)
                             & ~shown["risk_level"].isin(["Warning", "Severe"])]
            k5.metric("Other districts where Warning is possible", len(possible),
                      help="At least 1 in 4 weather versions x AI models reach Warning, even "
                           "though the main forecast doesn't.")
        legend()

        map_col, side_col = st.columns([3, 2])
        with map_col:
            clicked = draw_map(live, "live_map", focus)
        with side_col:
            options = shown.sort_values("probability", ascending=False)
            labels = (options["district"] + ", " + options["state"]).tolist()
            default = 0
            if clicked in set(options["district_id"]):
                default = int((options["district_id"] == clicked).to_numpy().argmax())
            choice = st.selectbox("District details (or click the map)", labels, index=default)
            row = options.iloc[labels.index(choice)]
            st.markdown(f"### {row['district']}, {row['state']}")
            st.markdown(f"**Risk: {row['risk_level']}**: {LEVEL_MEANING[row['risk_level']]}")
            likely = (f" (likely between {pct(row['chance_low'])} and {pct(row['chance_high'])})"
                      if "chance_low" in row else "")
            st.write(f"Chance a flood starts this week: **{pct(row['chance'])}**{likely}. "
                     f"That's {row['times_normal']:.1f}x the usual chance. "
                     f"{people(row['population'])} people live here.")
            if "confidence" in row:
                st.markdown(f"**Confidence: {row['confidence']}**. {row['confidence_reason']}")
                st.caption("Risk level in each of the weather versions x AI models:")
                st.plotly_chart(scenario_bar(row), width="stretch", key="scenario_bar")
            if bool(row.get("never_seen", False)):
                st.warning(f"Never seen before: {row['never_seen_note']}. The AI learned from "
                           "2000-2019 and may underestimate this.")
            if row.get("data_quality", "Good") != "Good":
                st.caption(f"Data check: {row['data_notes']}.")

            if "rain_p10" in row:
                st.markdown(f"**Rain in the next 7 days:** most likely about "
                            f"**{row['rain_next_7d']:.0f} mm**, likely between "
                            f"{row['rain_p10']:.0f} and {row['rain_p90']:.0f} mm.")
                st.dataframe(pd.DataFrame({
                    "rain in the next 7 days": ["under 50 mm", "50 to 150 mm", "over 150 mm"],
                    "chance (share of weather versions)": [
                        pct(row["rain_share_under_50"]), pct(row["rain_share_50_150"]),
                        pct(row["rain_share_over_150"])]}), hide_index=True, width="stretch")
            else:
                st.write(f"Rain forecast, next 7 days: **{row['rain_next_7d']:.0f} mm**.")
            st.caption(f"Upstream along the river: {row['up_rain_next_7d']:.0f} mm forecast."
                       + (f" {100 * row['catchment_outside_india']:.0f}% of the area draining "
                          "into this district's main river lies outside India."
                          if row["catchment_outside_india"] >= 0.2 else ""))
            st.markdown("**Why the AI rated it this way:**")
            st.markdown(reasons_list(row["reasons"]))

            with st.expander("What if? See how the risk would change"):
                live_features = load_live_features()
                if live_features is None or row["district_id"] not in live_features.index:
                    st.caption("Press **Refresh the forecast now** in the side panel to use this.")
                else:
                    st.caption("Forecasts and measurements are never exact. Move the sliders to "
                               "see what the AI would say if they were off.")
                    rain_f = st.slider("Rain forecast (district and region)", 50, 200, 100, 10,
                                       format="%d%%", key="whatif_rain")
                    up_f = st.slider("Rain forecast upstream", 50, 200, 100, 10, format="%d%%",
                                     key="whatif_up")
                    soil_f = st.slider("Soil wetness", 70, 130, 100, 5, format="%d%%",
                                       key="whatif_soil")
                    now = live_features.loc[[row["district_id"]], info["features"]]
                    changed = features.perturb(now, "rain forecast", rain_f / 100)
                    changed = features.perturb(changed, "upstream forecast", up_f / 100)
                    changed = features.perturb(changed, "soil", soil_f / 100)
                    models = load_models()
                    score_now = model.predict(models, now)[0]
                    score_new = model.predict(models, changed[info["features"]])[0]
                    st.metric("Risk with these changes", risk_level(score_new, levels),
                              f"chance {pct(chance(score_new))} (now {pct(chance(score_now))})",
                              delta_color="off")

            history = load_history()
            if history is not None:
                h = history[history["district_id"] == row["district_id"]].sort_values("run_date")
                if h["run_date"].nunique() >= 2:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=h["run_date"], y=100 * h["chance_high"],
                                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
                    fig.add_trace(go.Scatter(x=h["run_date"], y=100 * h["chance_low"], fill="tonexty",
                                             fillcolor="rgba(25,113,194,0.15)", line=dict(width=0),
                                             name="likely range", hoverinfo="skip"))
                    fig.add_trace(go.Scatter(x=h["run_date"], y=100 * h["chance"],
                                             mode="lines+markers", name="chance",
                                             line=dict(color="#1971c2", width=2)))
                    fig.update_layout(height=220, title="How the risk changed with each update",
                                      yaxis_title="%", margin=dict(l=10, r=10, t=40, b=10),
                                      legend=dict(orientation="h", y=-0.3))
                    st.plotly_chart(fig, width="stretch", key="history_chart")
                else:
                    st.caption("A chart of how this district's risk changes appears here once the "
                               "forecast has been refreshed on two or more days.")

            if row["district_id"] in forecast_rain.index:
                daily = forecast_rain.loc[row["district_id"]].rename("rain_mm").reset_index()
                daily.columns = ["date", "rain_mm"]
                fig = px.bar(daily, x="date", y="rain_mm", labels={"rain_mm": "mm", "date": ""},
                             title="Main rain forecast, next 7 days", height=240)
                fig.update_traces(marker_color="#1971c2")
                fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, width="stretch", key="rain_chart")

        st.markdown("#### Alerts that would be sent this week")
        alerts = shown[shown["risk_level"].isin(["Warning", "Severe"])]
        if alerts.empty:
            st.success("No district is at Warning level or above this week.")
        else:
            for a in alerts.head(10).itertuples():
                st.info(alert_message(a, language))
                if "share_warning_plus" in alerts:
                    st.caption(f"Warning level or higher in {100 * a.share_warning_plus:.0f}% of "
                               f"weather versions x AI models · confidence: {a.confidence}")
        st.markdown("#### Top 15 districts by risk")
        top = shown.head(15).copy()
        top["chance"] = [pct(c) for c in top["chance"]]
        columns = ["district", "state", "risk_level", "chance"]
        if "chance_low" in top:
            top["likely range"] = [f"{pct(lo)} to {pct(hi)}" for lo, hi in
                                   zip(top["chance_low"], top["chance_high"])]
            columns += ["likely range", "confidence"]
        st.dataframe(
            top[columns + ["rain_next_7d", "population"]]
            .rename(columns={"rain_next_7d": "rain next 7d (mm)"})
            .style.format({"rain next 7d (mm)": "{:.0f}", "population": "{:,.0f}"}),
            hide_index=True, width="stretch")

# ---- Tab 2: how sure is it? ---------------------------------------------------
with tab_sure:
    st.markdown(
        "Real flood-warning systems don't just say what will happen: they also say **how sure "
        "they are**. Rain forecasts can be wrong, measurements can be missing, and no model is "
        "perfect. Here is how this system deals with that.")
    if live is not None and "confidence" in live:
        shown = live if focus == "All India" else live[live["state"] == focus]
        conf = shown["confidence"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("High confidence", int(conf.get("High", 0)))
        c2.metric("Medium confidence", int(conf.get("Medium", 0)))
        c3.metric("Low confidence", int(conf.get("Low", 0)))
        at_risk = shown[shown["risk_level"] != "Low"]
        if len(at_risk) and at_risk["model_spread"].median() > 0:
            ratio = at_risk["weather_spread"].median() / at_risk["model_spread"].median()
            source = ("the weather forecast" if ratio > 1.25 else
                      "the AI models" if ratio < 0.8 else "both, about equally")
            c4.metric("Main source of uncertainty where there's risk", source.capitalize(),
                      f"weather spread is {ratio:.1f}x the model spread", delta_color="off",
                      help="For districts at Watch or higher: how much the answers spread because "
                           "of the 31 weather versions, compared with the 10 AI models.")
        else:
            c4.metric("Main source of uncertainty where there's risk", "-",
                      help="No district is at Watch or higher.")
        st.markdown("##### Confidence map this week")
        legend(CONFIDENCE_COLOURS, CONFIDENCE_MEANING)
        draw_map(live, "confidence_map", focus, colour_by="confidence")
        st.caption(freshness_note(run_info))
    else:
        st.info("Press **Refresh the forecast now** in the side panel to see this week's confidence map.")

    st.markdown("""
##### The uncertainties, and what the system does about each
| Uncertainty | What this system does | Not covered yet |
|---|---|---|
| **Weather:** how much rain, where, forecast errors | **Ensemble forecasting:** runs the AI on 31 versions of the weather forecast (US GFS ensemble) and reports the spread | Combining several ensembles (e.g. ECMWF's 51 versions) |
| **Model:** the AI is a simplification | **Model ensemble:** 10 models, each trained on a different random mix of past years. Their disagreement is the model's own uncertainty | Physics-based river models |
| **Probabilities:** does "12%" mean 12%? | **Calibration:** chances adjusted on years the AI didn't train on, then checked on 2022-23 (chart below) | - |
| **Hydrology:** soil, rivers, run-off | Soil wetness and rain upstream (even in Nepal and Tibet) are inputs, and the sensitivity test shows how much they matter | Live river gauges and groundwater (no free real-time data) |
| **Data:** missing, faulty or late readings | **Data checks:** missing NASA data, two rain sources disagreeing, impossible values, old soil data all lower the confidence | Rain-gauge networks |
| **Updates:** new observations arrive daily | **Data assimilation (simple):** every refresh uses the newest observations, and each run is logged so you can see the risk change ("Real 2024-25 floods" shows this) | Correcting the forecast with live river levels |
| **Geography:** maps can be wrong, cities change | Sensitivity test shows what happens if the landscape data is 20% off | Riverbed changes, city drainage |
| **Climate:** the past is less like the future | **"Never seen before" flag** when forecast rain is beyond anything in 2000-2019 records, which lowers confidence | Climate-change scenarios |
""")
    left, right = st.columns(2)
    with left:
        st.markdown("##### Do the AI's chances come true?")
        if (OUTPUTS / "07_reliability.png").exists():
            st.image(str(OUTPUTS / "07_reliability.png"))
        brier = info.get("brier")
        if brier:
            st.caption(f"Checked on 2022-23, years the AI never saw. Points on the dashed line "
                       f"mean honest chances. Brier score {brier['calibrated']} (lower is better; "
                       f"always guessing the average scores {brier['always_average']}). Flood "
                       "records were much more complete in 2022-23 than in earlier years, so "
                       "real floods happened more often than the AI's chances suggest. So for "
                       "live forecasts, the chances are re-adjusted on the most recent years "
                       "(2020-2023).")
    with right:
        st.markdown("##### What the forecast is most sensitive to")
        if (OUTPUTS / "07_sensitivity.png").exists():
            st.image(str(OUTPUTS / "07_sensitivity.png"))
        if info.get("sensitivity"):
            st.dataframe(pd.DataFrame(info["sensitivity"]).iloc[::-1], hide_index=True,
                         width="stretch")
            st.caption("Sensitivity analysis on monsoon weeks of 2022-23: each group of inputs "
                       "was made 20% higher and 20% lower, and we counted how many risk levels "
                       "changed. The rain forecast matters most, so better forecasts mean "
                       "better warnings.")

# ---- Tab 3: replay -------------------------------------------------------------
with tab_replay:
    replay = load_replay().merge(districts[["district_id", "district", "state", "lat", "lon"]],
                                 on="district_id")
    replay = replay.merge(static[["district_id", "population"]], on="district_id")
    if focus != "All India":
        replay = replay[replay["state"] == focus]
    weeks = sorted(replay["date"].dt.date.unique())
    floods_per_week = replay.groupby(replay["date"].dt.date)["flood_next_7d"].sum()
    st.markdown("Pick a week in **2022-2023**. These years were **hidden from the AI during "
                "training**, so this shows how it would have done for real. Blue dots mark "
                "districts where a flood really started that week.")
    week = st.select_slider("Week starting", options=weeks, value=floods_per_week.idxmax(),
                            format_func=lambda d: d.strftime("%d %b %Y"))
    this_week = replay[replay["date"].dt.date == week].copy()
    this_week["risk_level"] = this_week["probability"].map(lambda p: risk_level(p, levels))
    this_week["times_normal"] = this_week["probability"] / base_rate
    real = this_week[this_week["flood_next_7d"] == 1].copy()

    flagged = this_week["risk_level"] != "Low"
    warned = this_week["risk_level"].isin(["Warning", "Severe"])
    flooded = this_week["flood_next_7d"] == 1
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Floods that started this week", len(real))
    r2.metric("...flagged by the AI (Watch or higher)", int((flagged & flooded).sum()))
    r3.metric("...at Warning or higher", int((warned & flooded).sum()))
    r4.metric("People living in those districts", people(real["population"].sum()))
    legend()
    clicked = draw_map(this_week, "replay_map", focus, flood_markers=real)

    st.markdown("##### Real floods that week, and what the AI said beforehand")
    real["AI chance"] = chance(real["probability"])
    st.dataframe(
        real.sort_values("probability", ascending=False)[
            ["district", "state", "risk_level", "AI chance", "rain_next_7d", "reasons"]]
        .rename(columns={"rain_next_7d": "rain that week (mm)", "reasons": "AI's top reasons"})
        .style.format({"AI chance": "{:.1%}", "rain that week (mm)": "{:.0f}"}),
        hide_index=True, width="stretch")

    st.markdown("##### One district over two years: did the AI's risk rise before real floods?")
    totals = replay.groupby("district_id")["flood_next_7d"].sum().sort_values(ascending=False)
    names = districts.set_index("district_id")
    choices = totals.index.tolist()
    default = choices.index(clicked) if clicked in choices else 0
    pick = st.selectbox("District", choices, index=default,
                        format_func=lambda d: f"{names.at[d, 'district']}, {names.at[d, 'state']} "
                                              f"({totals[d]} floods)")
    history = replay[replay["district_id"] == pick].sort_values("date")
    fig = go.Figure()
    if "model_high" in history:  # band: where the 10 AI models disagree
        fig.add_trace(go.Scatter(x=history["date"], y=100 * chance(history["model_high"]),
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=history["date"], y=100 * chance(history["model_low"]),
                                 fill="tonexty", fillcolor="rgba(25,113,194,0.15)",
                                 line=dict(width=0), name="range across AI models",
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=history["date"], y=100 * chance(history["probability"]),
                             mode="lines", name="AI flood chance",
                             line=dict(color="#1971c2", width=2)))
    floods_here = history[history["flood_next_7d"] == 1]
    fig.add_trace(go.Scatter(x=floods_here["date"], y=100 * chance(floods_here["probability"]),
                             mode="markers", name="A flood really started",
                             marker=dict(color="#c92a2a", size=10, symbol="diamond")))
    for level, dash in (("warning", "dash"), ("severe", "dot")):
        fig.add_hline(y=100 * float(chance(levels[level])), line_dash=dash, line_color="#868e96",
                      annotation_text=level.capitalize(), annotation_position="top left")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="chance a flood starts that week (%)",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch", key="replay_timeline")

# ---- Tab 4: real 2024-2025 floods, real forecasts --------------------------------
with tab_real:
    detail, summary, sources = load_real_test()
    if detail is None:
        st.warning("These results are missing (developers: run step 9, `src/09_real_forecast_test.py`).")
    else:
        st.markdown(
            "**The toughest test.** Seven big floods from 2024 and 2025, none of them used in "
            "training. For each one we stand **1 to 6 days before it started** and give the AI "
            "only the weather forecasts that were **actually issued on that day** (from "
            "Open-Meteo's forecast archive), exactly like a real warning system.")
        flooded = detail[detail["flooded"]]
        by_lead = flooded.groupby("lead_days").agg(
            ai_warning=("warning", "mean"), ai_watch=("watch", "mean"),
            perfect=("warning_perfect", "mean"), rule=("rule_alert", "mean")) * 100
        three = by_lead.loc[3]
        others = detail[~detail["flooded"] & (detail["lead_days"] == 3)]
        c1, c2, c3 = st.columns(3)
        c1.metric("Flooded districts flagged 3 days ahead (Watch or higher)", f"{three['ai_watch']:.0f}%")
        c2.metric("...at Warning or higher", f"{three['ai_warning']:.0f}%",
                  f"other districts in those states warned: {100 * others['warning'].mean():.0f}%",
                  delta_color="off")
        c3.metric("Simple 'heavy rain forecast' rule, same forecasts", f"{three['rule']:.0f}%",
                  f"other districts alerted: {100 * others['rule_alert'].mean():.0f}%",
                  delta_color="off")
        st.caption(
            "The AI is more selective than the simple rule: it warns fewer of the other districts. "
            "Many of those were probably flooded too (official lists name only the worst-hit "
            "districts), so not all of them are false alarms. The main miss, Tripura, was a "
            "forecast failure: about 80 mm was forecast and 370-580 mm fell. With the rain that "
            "really fell, the AI would have warned all 8 districts. This is exactly why the "
            "live forecast now also runs 31 versions of the weather.")

        fig = go.Figure()
        for col, name, colour, dash in [
                ("ai_watch", "AI: Watch or higher", "#e0a800", "solid"),
                ("ai_warning", "AI: Warning or higher", "#f08c00", "solid"),
                ("perfect", "AI with a perfect forecast (Warning+)", "#868e96", "dot"),
                ("rule", "Simple rain rule", "#1971c2", "dash")]:
            fig.add_trace(go.Scatter(x=by_lead.index, y=by_lead[col], name=name, mode="lines+markers",
                                     line=dict(color=colour, dash=dash, width=3)))
        fig.update_layout(height=330, xaxis_title="days before the flood started",
                          yaxis_title="% of flooded districts flagged", yaxis_range=[0, 100],
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.18))
        fig.update_xaxes(autorange="reversed", dtick=1)
        st.plotly_chart(fig, width="stretch", key="real_leads")

        events = summary["event"].unique().tolist()
        left, right = st.columns([3, 1])
        pick_event = left.selectbox("Look at one flood", events)
        lead = right.slider("Days before it started", 1, 6, 3)
        ev = detail[(detail["event"] == pick_event) & (detail["lead_days"] == lead)].copy()
        ev["times_normal"] = ev["probability"] / base_rate
        ev["rain_next_7d"] = ev["rain_next_7d_forecast"]
        markers = ev[ev["flooded"]].merge(districts[["district_id", "lat", "lon"]], on="district_id")
        st.caption(f"Map: the AI's risk {lead} day(s) before the flood, using the forecast issued "
                   "that day. Blue dots = districts that flooded. Grey = outside the test.")
        legend()
        draw_map(ev, f"real_{lead}", ev["state"].unique().tolist(), flood_markers=markers)

        st.markdown("##### How the warning updated as the flood came closer")
        evolution = detail[(detail["event"] == pick_event) & detail["flooded"]].copy()
        evolution["chance (%)"] = 100 * chance(evolution["probability"])
        fig = px.line(evolution.sort_values("lead_days"), x="lead_days", y="chance (%)",
                      color="district", markers=True, height=330)
        fig.add_hline(y=100 * float(chance(levels["warning"])), line_dash="dash",
                      line_color="#f08c00", annotation_text="Warning level",
                      annotation_position="top left")
        fig.update_xaxes(autorange="reversed", dtick=1, title="days before the flood started")
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch", key="real_evolution")
        st.caption("Each day the forecast was issued again with the newest observations, and "
                   "the AI's chance was updated. Real warning systems work like this (data "
                   "assimilation): predictions are refreshed as new data arrives.")

        flooded_now = ev[ev["flooded"]].sort_values("probability", ascending=False).copy()
        flooded_now["AI chance"] = chance(flooded_now["probability"])
        st.dataframe(
            flooded_now[["district", "state", "risk_level", "AI chance", "rain_next_7d_forecast",
                         "rain_next_7d_actual", "up_rain_next_7d_forecast"]]
            .rename(columns={"risk_level": "AI risk",
                             "rain_next_7d_forecast": "rain forecast (mm)",
                             "rain_next_7d_actual": "rain that fell (mm)",
                             "up_rain_next_7d_forecast": "upstream forecast (mm)"})
            .style.format({"AI chance": "{:.1%}", "rain forecast (mm)": "{:.0f}",
                           "rain that fell (mm)": "{:.0f}", "upstream forecast (mm)": "{:.0f}"}),
            hide_index=True, width="stretch")
        with st.expander("Where the list of floods comes from"):
            for event, group in sources.groupby("event", sort=False):
                links = " · ".join(f"[source {i + 1}]({u})" for i, u in enumerate(group["source"].unique()))
                st.markdown(f"- **{event}** (started {group['start_date'].iloc[0]}): "
                            f"{len(group)} districts. {links}")

# ---- Tab 5: satellite check -------------------------------------------------------
SATELLITE_AI = {  # where to find what the AI said before each flood
    "assam_2022": ("replay", "AI risk the week before (replay, 2022)"),
    "bihar_2024": ("Bihar floods (Kosi and Gandak)", "AI risk 3 days before (real forecast)"),
    "punjab_2025": ("Punjab floods", "AI risk 3 days before (real forecast)"),
}
with tab_sat:
    sat = load_satellite()
    if sat is None:
        st.warning("These images are missing (developers: run step 10, `src/10_satellite_floods.py`).")
    else:
        st.markdown(
            "Real images from the **Sentinel-1 radar satellite**, which sees through monsoon clouds. "
            "Calm water reflects radar away, so it looks **dark**. We compare a dry-season image with "
            "one taken during the flood: **blue = new water**. (Some flooded rice fields are "
            "included, and flooded city streets can't be seen this way.)")
        replay_all = load_replay()
        real_detail = load_real_test()[0]
        for slug, group in sat.groupby("showcase", sort=False):
            st.subheader(group["event"].iloc[0])
            st.image(str(OUTPUTS / "satellite" / f"{slug}.png"))
            top = group.sort_values("flooded_km2", ascending=False).head(6).copy()
            source, label = SATELLITE_AI.get(slug, (None, None))
            if source == "replay":
                window = replay_all[replay_all["date"].between("2022-06-06", "2022-06-20")]
                score = window.groupby("district_id")["probability"].max()
            elif source and real_detail is not None:
                rows = real_detail[(real_detail["event"] == source) & (real_detail["lead_days"] == 3)]
                score = rows.set_index("district_id")["probability"]
            else:
                score = pd.Series(dtype=float)
            top["score"] = top["district_id"].map(score)
            top["AI chance"] = [float(chance(s)) if pd.notna(s) else float("nan") for s in top["score"]]
            top[label or "AI risk"] = top["score"].map(
                lambda p: risk_level(p, levels) if pd.notna(p) else "-")
            st.dataframe(
                top[["district", "state", "flooded_km2", label or "AI risk", "AI chance"]]
                .rename(columns={"flooded_km2": "new water seen by radar (km2)"})
                .style.format({"AI chance": "{:.1%}", "new water seen by radar (km2)": "{:.0f}"},
                              na_rep="-"),
                hide_index=True, width="stretch")
            st.caption(f"Images: {group['date_before'].iloc[0]} (dry season) and "
                       f"{group['date_flood'].iloc[0]} (flood). Source: ESA Copernicus Sentinel-1, "
                       "via Microsoft Planetary Computer.")

# ---- Tab 6: how it works -------------------------------------------------------
with tab_about:
    n_models = len(info["model_files"])
    how_trained = ("each trained on a different random mix of the 2000-2019 years"
                   if info.get("model_ensemble") == "bootstrap" else "with different random seeds")
    st.markdown(f"""
### The idea
Every week, for each of India's 731 districts, the AI estimates the chance that a flood starts
in the next 7 days, and how sure it is. It learned from **12,700+ district-level floods recorded
since 2000**.

### What makes it work
- **Rain upstream, even outside India.** Assam floods when it pours in Tibet and Bhutan, and
  Bihar when it pours in Nepal. We trace every district's main river upstream using river-basin
  maps and watch the rain over that whole area.
- **How unusual the rain is for that place.** 100 mm in a week floods parts of Rajasthan but is
  normal in Kerala.
- **Ground that's already soaked** can't absorb more, so the rain runs straight off.
- **Snow is not rain.** Snow stays on the mountains, so we only count liquid rain, and we track
  snow upstream separately because it can melt later.
- **The landscape:** low, flat land near big rivers floods first.
- **Honest uncertainty:** 31 versions of the weather x {n_models} AI models give a likely range
  and a confidence level for every district (see *How sure is it?*).

### Data (all free and open, no accounts needed)
| What | Source |
|---|---|
| Past floods (the answers the AI learns from) | **India Flood Inventory**: IIT Delhi HydroSense Lab with IMD |
| Daily rain, snow, temperature, soil wetness | **NASA POWER** (MERRA-2: satellite observations + weather model) |
| River basins and how they connect | **HydroBASINS** (HydroSHEDS) |
| Land height, slope, low-lying land | **Copernicus DEM**, measured by the TanDEM-X radar satellites |
| Population | **WorldPop** 2020 (census + satellite images of buildings) |
| Major rivers | Natural Earth |
| 7-day rain forecast (live) | Open-Meteo |
| 31 versions of the rain forecast (live) | **GFS ensemble** (NOAA), via Open-Meteo |
| Archived forecasts, for the 2024-25 test | Open-Meteo Previous Runs archive |
| Flood images | ESA Copernicus **Sentinel-1** radar, via Microsoft Planetary Computer |
| District boundaries | geoBoundaries (from the Government LGD directory) |

### The model
{n_models} **LightGBM** gradient-boosted tree models, {how_trained}, averaged. They use
{len(info['features'])} inputs and were tuned on 2020-2021. Their scores are calibrated into
honest probabilities.

### Three honest tests
1. **Unseen years:** graded on every district-week of 2022-2023 (below, and the Replay tab).
2. **Real forecasts:** seven big 2024-25 floods, predicted only with the forecasts issued
   before them (the *Real 2024-25 floods* tab).
3. **Seen from space:** Sentinel-1 radar images confirm where the water really was
   (the *Satellite check* tab).
""")
    st.markdown("### Test 1 results: unseen years 2022-2023")
    st.dataframe(pd.DataFrame(info["test_results"]), hide_index=True, width="stretch")
    same = info["same_alerts_comparison"]
    st.success(
        f"With the same number of alerts ({same['alerts']:,}), the AI caught "
        f"**{same['ai_caught']}** of {same['total_floods']:,} floods, compared with "
        f"**{same['rule_caught']}** for a simple 'heavy rain forecast' rule: "
        f"**{100 * (same['ai_caught'] / same['rule_caught'] - 1):.0f}% more floods caught**.")
    st.image(str(OUTPUTS / "07_feature_importance.png"),
             caption="What the AI relies on most (SHAP values)")
    st.markdown("""
### Limitations (and what we'd do next)
- Warnings are only as good as the rain forecast (see Tripura in the 2024-25 test).
- Flood records are incomplete. Some floods were never reported, so some "false alarms" may be
  real floods.
- District level only. **Next:** village-level maps using Sentinel-1 radar flood images,
  river-gauge data from the Central Water Commission, and SMS alerts in every state language.
""")
