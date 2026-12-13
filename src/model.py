"""
Helpers for using the trained AI model, shared by training (step 7), live
prediction (step 8) and the app. You don't run this file directly.

The "model" is really several LightGBM models (see step 7). We average their
answers: each one makes slightly different mistakes, so the average is
steadier. How much they DISAGREE tells us how unsure the model itself is.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
import features


def load():
    """Return (list of models, info dict) saved by step 7."""
    info = json.loads((config.MODELS / "model_info.json").read_text())
    models = [lgb.Booster(model_file=str(config.MODELS / name)) for name in info["model_files"]]
    return models, info


def predict_all(models, X: pd.DataFrame) -> np.ndarray:
    """Every model's answer separately: shape (number of models, rows)."""
    return np.array([m.predict(X) for m in models])


def predict(models, X: pd.DataFrame) -> np.ndarray:
    """The AI's score (0-1) that a flood starts in the next 7 days, for each
    row: the average of all the models. Alert levels are set on this score."""
    return predict_all(models, X).mean(axis=0)


def calibrate(scores, info: dict) -> np.ndarray:
    """Turn the AI's scores into honest probabilities ("12%" should come true
    about 12 times in 100), using the correction fitted in step 7 on years the
    model didn't train on (Platt scaling: a straight line on the log-odds scale)."""
    scores = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    calibration = info.get("calibration")
    if not calibration:
        return scores
    log_odds = np.log(scores / (1 - scores))
    return 1 / (1 + np.exp(-(calibration["slope"] * log_odds + calibration["intercept"])))


def contributions(models, X: pd.DataFrame) -> np.ndarray:
    """How much each input pushed each prediction up or down (SHAP values),
    averaged over the models. The last column (the baseline) is dropped."""
    return np.mean([m.predict(X, pred_contrib=True)[:, :-1] for m in models], axis=0)


def explain(models, X: pd.DataFrame, n: int = 3) -> list[str]:
    """The top `n` reasons pushing each prediction UP, in plain English."""
    contrib = contributions(models, X)
    names = np.array(X.columns)
    reasons = []
    for row in contrib:
        top = [j for j in np.argsort(-row)[:n] if row[j] > 0]
        reasons.append("; ".join(features.DESCRIPTIONS[names[j]] for j in top))
    return reasons


def importance(models, X: pd.DataFrame) -> pd.Series:
    """How much each input matters on average (mean absolute SHAP value)."""
    return pd.Series(np.abs(contributions(models, X)).mean(axis=0), index=X.columns).sort_values()
