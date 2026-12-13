"""
Run the whole pipeline, step by step, with one command:

    .venv/bin/python run_all.py              # everything (about 1 hour the first time)
    .venv/bin/python run_all.py --from 6     # start at step 6 (re-train, re-predict)
    .venv/bin/python run_all.py --only 8     # just refresh this week's forecast

Downloads are saved, so running it again is much faster: finished downloads
are skipped.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    1: ("01_districts.py", "District map of India"),
    2: ("02_flood_history.py", "Past floods per district (India Flood Inventory)"),
    3: ("03_weather.py", "Daily weather per district (NASA POWER)"),
    4: ("04_river_basins.py", "Rivers traced upstream + upstream weather"),
    5: ("05_land.py", "Landscape, rivers and population"),
    6: ("06_build_dataset.py", "Training table"),
    7: ("07_train.py", "Train and test the AI model"),
    8: ("08_predict.py", "This week's live forecast"),
    9: ("09_real_forecast_test.py", "Test on real 2024-25 floods with archived forecasts"),
    10: ("10_satellite_floods.py", "Satellite flood images (Sentinel-1 radar)"),
}


def main():
    parser = argparse.ArgumentParser(description="Run the flood predictor pipeline.")
    parser.add_argument("--from", dest="start", type=int, default=1, help="first step to run")
    parser.add_argument("--only", type=int, help="run just this one step")
    args = parser.parse_args()
    steps = [args.only] if args.only else [n for n in STEPS if n >= args.start]

    for n in steps:
        script, title = STEPS[n]
        print(f"\n{'=' * 70}\nSTEP {n}: {title}\n{'=' * 70}", flush=True)
        started = time.time()
        result = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT)
        if result.returncode != 0:
            print(f"\nStep {n} failed (see the error above). Fix it, then continue with:\n"
                  f"    .venv/bin/python run_all.py --from {n}")
            sys.exit(result.returncode)
        print(f"Step {n} finished in {time.time() - started:.0f} s")

    print("\nAll done! Start the web app with:\n    .venv/bin/streamlit run app.py")


if __name__ == "__main__":
    main()
