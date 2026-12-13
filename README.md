<p align="center">
  <img src="packaging/icon.png" width="110" alt="India Flood AI icon">
</p>

<h1 align="center">India Flood AI</h1>

<p align="center">
  An open-source early-warning app that estimates the <b>chance of a flood starting in the
  next 7 days for every one of India's 731 districts</b>, and how sure it is.
</p>

It combines NASA satellite-based weather data, 31 versions of the weather forecast, rain
**upstream along each district's river (even in Nepal, Tibet and Bhutan)**, satellite
elevation maps and 24 years of recorded floods. It runs on **Windows and Linux** and uses only
free, open data: no accounts and no cloud.

> **This is a research and educational tool, not an official warning service.** Always follow
> the India Meteorological Department (IMD), the Central Water Commission (CWC) and your
> district administration.

<p align="center">
  <img src="outputs/satellite/assam_2022.png" width="900"
       alt="Sentinel-1 radar images of the June 2022 Assam floods">
  <br><i>Sentinel-1 radar images of the June 2022 Assam floods (new water in blue). The AI
  had Barpeta, Kamrup and Nalbari at <b>Severe</b> the week before.</i>
</p>

## Download and use

Get the latest version from the **[Releases page](../../releases)** (on the right of this
GitHub page).

### Windows
1. Download **`IndiaFloodAI-Setup-<version>.exe`** and open it.
2. If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.
   (This appears because the app isn't signed with a paid certificate.)
3. Click through the installer. No administrator password is needed.
4. Open **India Flood AI** from the Start menu or the desktop icon.

Prefer not to install? Download `IndiaFloodAI-Windows-portable.zip`, unzip it, and double-click
`IndiaFloodAI.exe`.

### Linux
1. Download **`IndiaFloodAI-x86_64.AppImage`**.
2. Right-click it, choose **Properties**, then **Permissions**, and tick **Allow executing file
   as program**.
3. Double-click it.

### Using the app
- The flood map opens in your **web browser**. It runs only on your computer: nothing is sent
  anywhere except requests for weather data.
- Press **Refresh the forecast now** in the side panel to download this week's weather and
  run the AI again. This takes about 15-20 minutes the first time each day.
- To close the app, press **Quit India Flood AI** in the side panel, or just close the browser
  tab: the app stops by itself about a minute later.

## What you can do in the app

| Tab | What it shows |
|---|---|
| **This week** | A risk map (Low, Watch, Warning, Severe). For each district: the chance of a flood with its likely range, the confidence level, the AI's top 3 reasons, a 7-day rain range, people living there, and a **What if?** panel (what if the rain forecast is 50% higher?). Alerts in English, Hindi or the state's own language. |
| **How sure is it?** | A confidence map, how each kind of uncertainty is handled, and the reliability and sensitivity charts. |
| **Replay 2022-2023** | Pick any past week and compare what the AI predicted with where floods really started. |
| **Real 2024-25 floods** | Seven big floods, predicted only with the forecasts that existed before them. |
| **Satellite check** | Sentinel-1 radar images of real floods next to the AI's earlier prediction. |
| **How it works** | Data, method and honest results. |

## How it works

1. **Learns from history.** The AI learned from 12,700+ district floods recorded since 2000 (India
   Flood Inventory) and the weather before each one. It uses 46 inputs: rain so far, the rain
   forecast, rain within 150 and 300 km, rain upstream along the district's main river (traced
   with river-basin maps), how soaked the soil is, how unusual the rain is for that place, snow
   upstream, the landscape (height, slope, low land near rivers), and how often the district
   flooded before.
2. **Predicts each week.** It downloads the latest NASA observations and the 7-day forecast, and
   scores every district.
3. **Says how sure it is.** It runs 31 versions of the weather forecast (NOAA's GFS ensemble)
   through 10 AI models, each trained on a different resample of past years. The 310 answers
   give a likely range, the share of scenarios at each risk level, and a High, Medium or Low
   confidence rating. Missing or conflicting data, and rain beyond anything on record, lower the
   confidence.

The model is gradient-boosted decision trees (LightGBM). Each prediction is explained with SHAP
values.

## How well it works (honest tests)

**1. Unseen years.** Every district and every week of 2022-2023, which the AI never saw:

| Method | ROC-AUC | PR-AUC | Floods caught | Alerts that were right |
|---|---|---|---|---|
| **AI (10 models, averaged)** | **0.888** | **0.198** | 58% | **11.4%** |
| Rule: heavy rain forecast | 0.859 | 0.129 | 65% | 7.3% |
| Rule: flood-prone district | 0.689 | 0.046 | 49% | 4.0% |

With the same number of alerts, the AI catches **14% more floods** than the rain rule. Random
guessing would be right 1.8% of the time.

**2. Real forecasts.** Seven big floods of 2024-2025 (Assam, Himachal, Tripura, Gujarat,
Vijayawada and Khammam, Bihar, Punjab), predicted using only the forecasts issued before them.
Three days before each flood:

| | Flooded districts flagged | Other districts in those states flagged |
|---|---|---|
| AI, Watch or higher | **100%** | 90% |
| AI, Warning or higher | **84%** | 71% |
| Simple rain rule | 100% | 83% |

The main miss was Tripura, where about 80 mm was forecast and 370-580 mm fell. Every flood in
the test list links its source (`data/manual/floods_2024_2025.csv`).

**3. Seen from space.** Sentinel-1 radar images of the Assam 2022, Bihar 2024 and Punjab 2025
floods confirm where the water was.

**What matters most** (sensitivity analysis): if the rain forecast is 20% off, 23% of risk
levels change. Wrong flood records change 12%, measured rain 6%, and upstream rain, soil
wetness and landscape data about 2% each. Better rain forecasts mean better warnings.

**Limitations:**
- Warnings are only as good as the rain forecast.
- Flood records are incomplete, so some "false alarms" may be unrecorded floods.
- The app works at district level only.
- Flooded city streets can't be seen in the radar images.
- Alert translations are drafts that native speakers should check.

## Run from source (for developers)

You need Python 3.11 or newer.

```bash
git clone https://github.com/<your-account>/india-flood-ai.git
cd india-flood-ai
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip ...
.venv/bin/streamlit run app.py                 # opens the app in your browser
.venv/bin/pip install -r requirements-dev.txt && .venv/bin/pytest -q   # run the checks
```

To rebuild all the data and retrain the AI (about an hour, mostly downloading):

```bash
.venv/bin/python run_all.py            # every step, in order
.venv/bin/python run_all.py --from 6   # only rebuild the training table, retrain, re-predict
.venv/bin/python run_all.py --only 8   # only refresh this week's forecast
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_districts.py` | 731 district outlines and states |
| 2 | `src/02_flood_history.py` | Past floods matched to districts (99% matched) |
| 3 | `src/03_weather.py` | Daily weather per district, 2000 to today (NASA POWER) |
| 4 | `src/04_river_basins.py` | Each district's river traced upstream, plus upstream weather |
| 5 | `src/05_land.py` | Landscape, rivers and population |
| 6 | `src/06_build_dataset.py` | Training table: 908,633 district-weeks, 46 inputs |
| 7 | `src/07_train.py` | Train 10 models, calibrate, test on 2022-2023, sensitivity analysis |
| 8 | `src/08_predict.py` | This week's forecast, with 31 weather versions, ranges and confidence |
| 9 | `src/09_real_forecast_test.py` | The 2024-25 test with archived real forecasts |
| 10 | `src/10_satellite_floods.py` | Sentinel-1 radar flood images |

Shared code:
- `src/features.py`: the 46 inputs, built the same way for training and live use
- `src/model.py`: averaging, calibration and explanations
- `src/uncertainty.py`: ranges, confidence and data checks
- `src/power.py`: NASA download
- `src/refresh.py`: the app's Refresh button
- `src/config.py`: settings
- `alerts.py`: alert text in 12 languages

## Building the desktop apps

The apps are built automatically by GitHub (`.github/workflows/build-apps.yml`). When a
release is published, GitHub's own Windows and Linux computers build them, check them with
`--self-test`, and attach them to the release.

To build the Linux app yourself:

```bash
.venv/bin/pip install -r requirements-app.txt -r requirements-dev.txt
.venv/bin/pyinstaller packaging/india_flood_ai.spec --noconfirm   # makes dist/IndiaFloodAI/
dist/IndiaFloodAI/IndiaFloodAI --self-test                          # checks it works
bash packaging/linux/build_appimage.sh                              # makes the AppImage
```

On Windows, build the same way with PyInstaller, then compile
`packaging/windows/installer.iss` with [Inno Setup](https://jrsoftware.org/isinfo.php).

## Project layout

```
app.py, alerts.py        the web app and its alert messages
src/                     the data pipeline (steps 1-10) and shared code
data/processed/          district map and tables the app needs
data/manual/             the hand-checked 2024-25 flood list, with sources
models/                  the 10 trained AI models and their settings
outputs/                 latest forecast, test results, charts, satellite images
packaging/               desktop app: launcher, icon, PyInstaller recipe, AppImage and installer
tests/                   automatic checks
.github/workflows/       builds the Windows and Linux apps
```

## Data and licences

- **Code:** MIT License (`LICENSE`).
- **Data and trained models:** each source keeps its own licence. The AI learned from the India
  Flood Inventory (CC BY-NC 4.0), so **the models and flood data are for non-commercial use**.
  District boundaries are under ODbL.
- Full credits, licences and citations: **[DATA_LICENSES.md](DATA_LICENSES.md)**.

With thanks to the HydroSense Lab at IIT Delhi and IMD (India Flood Inventory), NASA POWER,
HydroSHEDS, Copernicus and ESA, WorldPop, geoBoundaries, Natural Earth, Open-Meteo, NOAA and
Microsoft Planetary Computer.

## Contributing

Ideas, bug reports and improvements are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). We'd
especially welcome native speakers to check the alert translations in `alerts.py`.
