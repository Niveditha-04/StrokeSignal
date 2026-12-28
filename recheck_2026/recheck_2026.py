"""2026 recheck of the stroke models. Not part of the published 2023 paper.

The patients are split first and only the training part is balanced, so every
patient is tested once by a model that never saw them.

Run from the repository root:
    python recheck_2026/recheck_2026.py
"""
import math
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42
ROUNDS = 5
TARGET_RECALL = 0.80

MODELS = {
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(random_state=SEED, n_jobs=1),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=SEED),
    "Logistic regression": lambda: make_pipeline(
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


def out_of_sample_scores(X, y):
    """One score per patient and model, from a model that never saw the patient."""
    scores = {name: np.zeros(len(y)) for name in MODELS}
    rounds = StratifiedKFold(ROUNDS, shuffle=True, random_state=SEED)
    for train, test in rounds.split(X, y):
        # The missing BMI values are filled from the training patients only.
        bmi = X.iloc[train]["bmi"].median()
        X_train = X.iloc[train].fillna({"bmi": bmi})
        X_test = X.iloc[test].fillna({"bmi": bmi})
        X_train, y_train = RandomOverSampler(random_state=SEED).fit_resample(X_train, y[train])
        for name, build in MODELS.items():
            scores[name][test] = build().fit(X_train, y_train).predict_proba(X_test)[:, 1]
    scores["Always answering no"] = np.zeros(len(y))
    return scores


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/healthcare-dataset-stroke-data.csv"
    X, y = load(path)
    scores = out_of_sample_scores(X, y)
    strokes = int(y.sum())
    print(f"{len(y):,} patients, {strokes} with a stroke\n")

    print("At the usual 0.5 cutoff")
    print(f"{'Model':<22}{'Found':>7}{'False positives':>17}{'Accuracy':>10}{'ROC AUC':>9}{'PR AUC':>8}")
    for name, score in scores.items():
        flagged = score > 0.5
        print(
            f"{name:<22}{(flagged & (y == 1)).sum():>7}{(flagged & (y == 0)).sum():>17,}"
            f"{(flagged == y).mean():>10.1%}{roc_auc_score(y, score):>9.3f}"
            f"{average_precision_score(y, score):>8.3f}"
        )

    # One cutoff for each model, the highest that still finds the target number
    # of strokes. Patients who share the cutoff score are all flagged.
    target = math.floor(TARGET_RECALL * strokes)
    print(f"\nWith the cutoff lowered until at least {target} of {strokes} strokes are found")
    print(f"{'Model':<22}{'Cutoff':>9}{'Found':>7}{'False positives':>17}")
    for name in MODELS:
        score = scores[name]
        cutoff = np.sort(score[y == 1])[::-1][target - 1]
        flagged = score >= cutoff
        print(
            f"{name:<22}{cutoff:>9.4f}{(flagged & (y == 1)).sum():>7}{(flagged & (y == 0)).sum():>17,}"
        )


if __name__ == "__main__":
    main()
