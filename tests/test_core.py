"""
Quick checks that the important pieces work. Run from the project folder:
    pytest -q
They use the models and outputs included in the project, so no internet is needed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import features  # noqa: E402
import model  # noqa: E402
import uncertainty  # noqa: E402


def test_perturb_changes_only_its_group_and_keeps_shares_valid():
    rows = pd.DataFrame({name: [10.0] for name in features.ALL_FEATURES})
    rows["soil_top"] = 0.9
    wetter = features.perturb(rows, "soil", 1.3)
    assert wetter["soil_top"].iloc[0] == 1.0            # a share can't go above 1
    rainier = features.perturb(rows, "rain forecast", 2.0)
    assert rainier["rain_next_7d"].iloc[0] == 20.0      # the forecast doubled...
    assert rainier["rain_7d"].iloc[0] == 10.0           # ...but measured rain didn't


def test_uncertainty_summary_is_consistent():
    levels = {"watch": 0.01, "warning": 0.03, "severe": 0.09}
    rng = np.random.default_rng(0)
    cube = rng.uniform(0.0, 0.2, size=(31, 10, 5))     # weather versions x models x districts
    summary = uncertainty.summarise(cube, cube.mean(axis=(0, 1)), levels)
    shares = summary[["share_low", "share_watch", "share_warning", "share_severe"]].sum(axis=1)
    assert np.allclose(shares, 1)
    assert (summary["score_p10"] <= summary["score_p90"]).all()


def test_models_score_every_district():
    models, info = model.load()
    live = pd.read_parquet(config.OUTPUTS / "live_features.parquet")
    scores = model.predict(models, live[info["features"]])
    assert len(scores) == 731
    assert ((scores >= 0) & (scores <= 1)).all()
    chances = model.calibrate(np.sort(scores), info)
    assert (np.diff(chances) >= 0).all()                # calibration keeps the order


def test_more_rain_means_more_risk_on_average():
    models, info = model.load()
    live = pd.read_parquet(config.OUTPUTS / "live_features.parquet")[info["features"]]
    now = model.predict(models, live).mean()
    doubled = model.predict(models, features.perturb(live, "rain forecast", 2.0)).mean()
    assert doubled > now


def test_the_web_app_runs():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600).run()
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.tabs) == 6
