"""2026 follow up of the stroke models. Not part of the published 2023 paper.

The patients are split first and only the training part is balanced, so every
patient is tested once by a model that never saw them.

Run from the repository root:
    python recheck_2026/recheck_2026.py
    python recheck_2026/recheck_2026.py --repeats 20
"""
import argparse
import math

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42  # the main run, and the other repeats use 1, 2, 3 and so on
ROUNDS = 5
TARGET_RECALL = 0.80

MODELS = {
    "Random Forest": lambda seed: RandomForestClassifier(n_estimators=100, random_state=seed),
    "XGBoost": lambda seed: XGBClassifier(random_state=seed, n_jobs=1),
    "Decision Tree": lambda seed: DecisionTreeClassifier(random_state=seed),
    "Logistic regression": lambda seed: make_pipeline(
        StandardScaler(), LogisticRegression(random_state=0, max_iter=1000)
    ),
}


def load(path):
    data = pd.read_csv(path).drop(columns="id")
    data["gender"] = data["gender"].replace("Other", "Female")
    for column in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
        data[column] = LabelEncoder().fit_transform(data[column])
    stroke = data.pop("stroke").to_numpy()
    return data.astype(float), stroke


def folds(X, y, seed):
    return StratifiedKFold(ROUNDS, shuffle=True, random_state=seed).split(X, y)


def out_of_sample_scores(X, y, seed):
    """One score per patient and model, from a model that never saw the patient."""
    scores = {name: np.zeros(len(y)) for name in MODELS}
    for train, test in folds(X, y, seed):
        # The missing BMI values are filled from the training patients only.
        bmi = X.iloc[train]["bmi"].median()
        X_train = X.iloc[train].fillna({"bmi": bmi})
        X_test = X.iloc[test].fillna({"bmi": bmi})
        X_train, y_train = RandomOverSampler(random_state=seed).fit_resample(X_train, y[train])
        for name, build in MODELS.items():
            scores[name][test] = build(seed).fit(X_train, y_train).predict_proba(X_test)[:, 1]
    return scores


def flags_at_target_recall(X, y, scores, seed):
    """Who each model flags when its cutoff aims at the target recall.

    Each round scores its training patients with a second cross validation, takes
    the highest cutoff that finds the target share of their strokes, and applies
    it to the test patients. The test patients play no part in the choice.
    """
    flags = {name: np.zeros(len(y), dtype=bool) for name in MODELS}
    for train, test in folds(X, y, seed):
        inner = out_of_sample_scores(X.iloc[train].reset_index(drop=True), y[train], seed)
        target = math.ceil(TARGET_RECALL * y[train].sum())
        for name in MODELS:
            cutoff = np.sort(inner[name][y[train] == 1])[::-1][target - 1]
            flags[name][test] = scores[name][test] >= cutoff
    return flags


def run(X, y, seed):
    """Every number of one repeat, for each model."""
    scores = out_of_sample_scores(X, y, seed)
    flags = flags_at_target_recall(X, y, scores, seed)
    scores["Always answering no"] = np.zeros(len(y))
    results = {}
    for name, score in scores.items():
        flagged = score > 0.5
        results[name] = {
            "Strokes found": (flagged & (y == 1)).sum(),
            "False positives": (flagged & (y == 0)).sum(),
            "Accuracy": (flagged == y).mean(),
            "ROC AUC": roc_auc_score(y, score),
            "Average precision": average_precision_score(y, score),
            "Only 0 or 1 as scores": np.isin(score, [0, 1]).all(),
        }
        if name in flags:
            results[name]["Strokes found at 80%"] = (flags[name] & (y == 1)).sum()
            results[name]["False positives at 80%"] = (flags[name] & (y == 0)).sum()
    return results


def text(value):
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    return f"{value:,}" if isinstance(value, np.integer) else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", nargs="?", default="data/healthcare-dataset-stroke-data.csv")
    parser.add_argument("--repeats", type=int, default=1, help="also show the minimum and maximum")
    options = parser.parse_args()

    X, y = load(options.data)
    seeds = [SEED, *range(1, options.repeats)]
    runs = Parallel(n_jobs=-2)(delayed(run)(X, y, seed) for seed in seeds)
    print(f"{len(y):,} patients, {y.sum()} with a stroke")
    print(f"The 80% cutoffs are chosen inside the training folds. Repeats: {len(runs)}")
    for name, results in runs[0].items():
        print(f"\n{name}")
        for measure, value in results.items():
            others = [r[name][measure] for r in runs]
            spread = f"  ({text(min(others))} to {text(max(others))})" if len(runs) > 1 else ""
            print(f"  {measure:<24}{text(value):>7}{spread}")


if __name__ == "__main__":
    main()
