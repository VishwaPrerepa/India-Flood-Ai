"""
STEP 7: Train the AI model, test it honestly, and measure how sure it is.

Model: LightGBM, a "gradient-boosted decision tree" model. It builds hundreds
of small yes/no decision trees ("is the 7-day rain forecast above 120 mm? Is
the land flat?"), and each new tree fixes the mistakes of the ones before.

Model uncertainty: we train 10 models, each on a different random resample of
the training years (some years picked twice, some left out: a "bootstrap").
Each one learns a slightly different lesson from history. Averaging them gives
the prediction, and how much they DISAGREE shows how unsure the model is.

Honest testing: we train on 2000-2019, tune on 2020-2021, and grade the model
on 2022-2023, years it has NEVER seen. We also compare it with a simple rule,
"lots of rain forecast = flood". The AI is only worth it if it beats that rule.

This step also:
  - calibrates the scores into honest probabilities ("12%" should happen
    about 12 times in 100) and checks that on the unseen years,
  - runs a sensitivity analysis: how much does the risk change if each group
    of inputs (rain forecast, soil, landscape...) is 20% wrong?

Run:  python src/07_train.py      (about 5 minutes)
"""

import json

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score)

import config
import features
import model
import uncertainty

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

TRAIN, VALID, TEST = range(2000, 2020), range(2020, 2022), range(2022, 2024)  # match step 6
TARGET = "flood_next_7d"
# "bootstrap" = 10 models on resampled years (chosen after comparing with 5
# random-seed models on three tuning periods; see README), or "seeds"
MODEL_ENSEMBLE = "bootstrap"
N_BOOTSTRAP = 10
SEEDS = [1, 2, 3, 4, 5]
# Settings chosen by comparing versions on three tuning periods (2016-17,
# 2018-19, 2020-21). Small, cautious trees work best: flood records are
# noisy, so we stop the model from memorising quirks of the training years.
SETTINGS = dict(n_estimators=3000, learning_rate=0.02, num_leaves=15, min_child_samples=1000,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, verbose=-1)


def threshold_for_recall(y_true, scores, recall_wanted):
    """The score above which we'd raise an alert to catch `recall_wanted` of floods."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    i = np.argmin(np.abs(recall[:-1] - recall_wanted))
    return float(thresholds[i])


def report(name, y_true, scores, alert_threshold):
    alerts = scores >= alert_threshold
    caught = (alerts & (y_true == 1)).sum()
    return {
        "method": name,
        "ROC-AUC": round(roc_auc_score(y_true, scores), 3),
        "PR-AUC": round(average_precision_score(y_true, scores), 3),
        "floods caught": f"{caught}/{(y_true == 1).sum()} ({100 * caught / (y_true == 1).sum():.0f}%)",
        "alerts that were right": f"{100 * caught / max(alerts.sum(), 1):.1f}%",
        "alerts raised": int(alerts.sum()),
    }


def train_models(train, valid, X) -> list[str]:
    """Train the set of models and save each one. Returns the file names."""
    for old in config.MODELS.glob("flood_model_*.txt"):
        old.unlink()  # remove models from earlier runs
    names = []
    if MODEL_ENSEMBLE == "bootstrap":
        years = np.array(list(TRAIN))
        for k in range(N_BOOTSTRAP):
            # Pick 20 training years at random, allowing repeats
            picked = pd.Series(np.random.default_rng(100 + k).choice(years, size=len(years))
                               ).value_counts()
            weight = train["date"].dt.year.map(picked).fillna(0).to_numpy()
            keep = weight > 0
            m = lgb.LGBMClassifier(**SETTINGS, random_state=k)
            m.fit(train.loc[keep, X], train.loc[keep, TARGET], sample_weight=weight[keep],
                  eval_set=[(valid[X], valid[TARGET])], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(200, verbose=False)])
            names.append(f"flood_model_b{k + 1}.txt")
            m.booster_.save_model(str(config.MODELS / names[-1]), num_iteration=m.best_iteration_)
            print(f"   model {k + 1}: trained on years "
                  f"{', '.join(str(y)[2:] for y in sorted(picked.index))} "
                  f"({m.best_iteration_} trees)", flush=True)
    else:
        for seed in SEEDS:
            m = lgb.LGBMClassifier(**SETTINGS, random_state=seed)
            m.fit(train[X], train[TARGET], eval_set=[(valid[X], valid[TARGET])],
                  eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(200, verbose=False)])
            names.append(f"flood_model_{seed}.txt")
            m.booster_.save_model(str(config.MODELS / names[-1]), num_iteration=m.best_iteration_)
            print(f"   model {seed}: {m.best_iteration_} trees", flush=True)
    return names


def fit_calibration(scores, y) -> dict:
    """Platt scaling: a straight line on the log-odds scale that turns scores
    into probabilities matching how often floods really happened."""
    scores = np.clip(scores, 1e-6, 1 - 1e-6)
    log_odds = np.log(scores / (1 - scores)).reshape(-1, 1)
    fit = LogisticRegression(C=1e6).fit(log_odds, y)
    return {"slope": float(fit.coef_[0][0]), "intercept": float(fit.intercept_[0])}


def reliability(chance, y) -> pd.DataFrame:
    """Group predictions by their probability and see how often floods
    really followed. For an honest model the two numbers match."""
    edges = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 1]
    groups = pd.cut(chance, edges, include_lowest=True)
    table = (pd.DataFrame({"group": groups, "predicted": chance, "happened": y})
             .groupby("group", observed=True)
             .agg(predicted=("predicted", "mean"), happened=("happened", "mean"),
                  district_weeks=("happened", "size")).reset_index())
    table["group"] = table["group"].astype(str)
    return table


def main():
    data = pd.read_parquet(config.PROCESSED / "dataset.parquet")
    year = data["date"].dt.year
    train, valid, test = (data[year.isin(r)] for r in (TRAIN, VALID, TEST))
    X = features.ALL_FEATURES
    print(f"Training rows: {len(train):,}  tuning rows: {len(valid):,}  test rows: {len(test):,}")

    model_files = train_models(train, valid, X)
    models = [lgb.Booster(model_file=str(config.MODELS / f)) for f in model_files]

    # Pick alert levels on the tuning years (never on the test years!)
    p_valid = model.predict(models, valid[X])
    levels = {
        "watch": threshold_for_recall(valid[TARGET], p_valid, 0.75),
        "warning": threshold_for_recall(valid[TARGET], p_valid, 0.50),
        "severe": threshold_for_recall(valid[TARGET], p_valid, 0.25),
    }
    rule_threshold = threshold_for_recall(valid[TARGET], valid["rain_next_7d"].to_numpy(), 0.50)
    calibration = fit_calibration(p_valid, valid[TARGET].to_numpy())

    # Final exam on 2022-2023
    every_test = model.predict_all(models, test[X])
    p_test = every_test.mean(axis=0)
    y_test = test[TARGET].to_numpy()
    results = pd.DataFrame([
        report("AI model", y_test, p_test, levels["warning"]),
        report("Rule: rain forecast", y_test, test["rain_next_7d"].to_numpy(), rule_threshold),
        report("Rule: flood-prone district", y_test, test["past_floods_per_year"].to_numpy(),
               threshold_for_recall(valid[TARGET], valid["past_floods_per_year"].to_numpy(), 0.5)),
    ])
    print("\nTest results on 2022-2023 (unseen years), alerting at the 'warning' level:")
    print(results.to_string(index=False))
    print(f"\nFor reference, a flood starts in {100 * y_test.mean():.2f}% of district-weeks, "
          "so random guessing would be right that often.")

    # Fairest comparison: give both methods the SAME number of alerts
    n_alerts = int((p_test >= levels["warning"]).sum())

    def caught_with_top(scores):
        top = np.argsort(-scores)[:n_alerts]  # the n_alerts highest-scoring district-weeks
        return int(y_test[top].sum())

    ai_caught = caught_with_top(p_test)
    rule_caught = caught_with_top(test["rain_next_7d"].to_numpy())
    print(f"\nWith the same {n_alerts:,} alerts, the AI catches {ai_caught} floods and the "
          f"rain rule catches {rule_caught}: {100 * (ai_caught / rule_caught - 1):.0f}% more "
          "floods caught by the AI.")

    # ---- Are the probabilities honest? (calibration check on unseen years) ----
    meta_tmp = {"calibration": calibration}
    chance_test = model.calibrate(p_test, meta_tmp)
    table = reliability(chance_test, y_test)
    brier = {"raw_scores": round(brier_score_loss(y_test, p_test), 5),
             "calibrated": round(brier_score_loss(y_test, chance_test), 5),
             "always_average": round(brier_score_loss(y_test, np.full(len(y_test), y_test.mean())), 5)}
    print("\nHonest probabilities? On the unseen years 2022-2023:")
    print(table.round(4).to_string(index=False))
    print(f"Average predicted chance {100 * chance_test.mean():.2f}% vs floods that really "
          f"started {100 * y_test.mean():.2f}% of district-weeks (more floods were recorded in "
          "2022-23 than in earlier years).")
    print(f"Brier score (lower is better): calibrated {brier['calibrated']}, "
          f"always guessing the average {brier['always_average']}")

    # The check above is honest (fitted on 2020-21, tested on 2022-23) and shows
    # that floods were recorded more often recently. Live forecasts are for
    # today, so the calibration they use is refitted on the most recent years
    # (2020-2023). This only changes the percentages shown, never the risk
    # levels or the test scores.
    calibration_check = calibration
    recent = pd.concat([valid, test])
    calibration = fit_calibration(np.concatenate([p_valid, p_test]), recent[TARGET].to_numpy())
    print(f"Calibration for live forecasts refitted on 2020-2023: average chance "
          f"{100 * model.calibrate(p_test, {'calibration': calibration}).mean():.2f}% on 2022-23")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    top = max(table["predicted"].max(), table["happened"].max()) * 1.15
    ax.plot([0, top], [0, top], "--", color="#868e96", label="perfectly honest")
    ax.plot(table["predicted"], table["happened"], "o-", color="#1971c2", markersize=8,
            label="our AI (2022-2023)")
    for r in table.itertuples():
        ax.annotate(f"{r.district_weeks:,}", (r.predicted, r.happened), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color="#495057")
    ax.set_xlabel("chance the AI gave")
    ax.set_ylabel("how often a flood really started")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Do the AI's chances come true? (numbers = district-weeks)")
    ax.legend()
    fig.savefig(config.OUTPUTS / "07_reliability.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- Sensitivity analysis: what if an input group is 20% wrong? ----------
    monsoon = test[test["date"].dt.month.between(6, 9)].sample(20000, random_state=0)
    p0 = model.predict(models, monsoon[X])
    level0 = uncertainty.level_of(p0, levels)
    sensitivity = []
    for group, spec in features.INPUT_GROUPS.items():
        p_up = model.predict(models, features.perturb(monsoon[X], group, 1.2)[X])
        p_down = model.predict(models, features.perturb(monsoon[X], group, 0.8)[X])
        changed = ((uncertainty.level_of(p_up, levels) != level0)
                   | (uncertainty.level_of(p_down, levels) != level0))
        sensitivity.append({
            "inputs": spec["label"],
            "avg change in risk (%)": round(100 * ((np.abs(p_up - p0) + np.abs(p_down - p0)) / 2).mean()
                                            / p0.mean(), 1),
            "risk levels that change (%)": round(100 * changed.mean(), 1),
            "if 20% higher, risk changes by (%)": round(100 * (p_up.mean() / p0.mean() - 1), 1),
        })
    sensitivity = pd.DataFrame(sensitivity).sort_values("risk levels that change (%)")
    sensitivity.to_csv(config.OUTPUTS / "07_sensitivity.csv", index=False)
    print("\nSensitivity: if each group of inputs were 20% off (monsoon weeks, 2022-23):")
    print(sensitivity.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(sensitivity["inputs"], sensitivity["risk levels that change (%)"], color="#f08c00")
    for i, v in enumerate(sensitivity["risk levels that change (%)"]):
        ax.text(v + 0.3, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlabel("% of district risk levels that change if this input is 20% off")
    ax.set_title("What the forecast is most sensitive to")
    fig.savefig(config.OUTPUTS / "07_sensitivity.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Save everything the app and the live forecast need
    meta = {"features": X, "model_files": model_files, "model_ensemble": MODEL_ENSEMBLE,
            "alert_levels": levels, "rule_threshold_mm": rule_threshold,
            "calibration": calibration, "calibration_check": calibration_check, "brier": brier,
            "reliability": table.to_dict(orient="records"),
            "sensitivity": sensitivity.to_dict(orient="records"),
            "base_rate": float(data[TARGET].mean()),
            "test_results": results.to_dict(orient="records"),
            "same_alerts_comparison": {"alerts": n_alerts, "ai_caught": ai_caught,
                                       "rule_caught": rule_caught,
                                       "total_floods": int(y_test.sum())}}
    (config.MODELS / "model_info.json").write_text(json.dumps(meta, indent=2))
    results.to_csv(config.OUTPUTS / "07_test_results.csv", index=False)
    print(f"\nSaved {len(models)} models to models/")

    # Keep the test-year predictions (and the reasons behind them) so the app
    # can replay 2022-2023
    replay = test[["date", "district_id", TARGET, "rain_7d", "rain_next_7d",
                   "up_rain_next_7d"]].copy()
    replay["probability"] = p_test
    replay["model_low"] = np.percentile(every_test, 10, axis=0)
    replay["model_high"] = np.percentile(every_test, 90, axis=0)
    replay["reasons"] = model.explain(models, test[X])
    replay.to_parquet(config.OUTPUTS / "replay_2022_2023.parquet", index=False)

    # Which inputs matter most? (average SHAP value of each input)
    importance = model.importance(models, test[X].sample(min(5000, len(test)), random_state=0))
    importance.to_csv(config.OUTPUTS / "07_feature_importance.csv", header=["importance"])
    top15 = importance.tail(15)  # the 15 most important inputs, for a readable chart
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([features.DESCRIPTIONS[f] for f in top15.index], top15.values, color="#2b6cb0")
    ax.set_title("The 15 inputs the AI relies on most")
    ax.set_xlabel("average impact on the prediction (SHAP)")
    fig.savefig(config.OUTPUTS / "07_feature_importance.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("Saved charts to outputs/ (feature importance, reliability, sensitivity)")
    print("\nTop 5 inputs:", ", ".join(importance.index[::-1][:5]))


if __name__ == "__main__":
    main()
