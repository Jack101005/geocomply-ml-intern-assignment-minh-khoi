"""Part 1: train the model and evaluate it on accounts it has never seen.

Run:  python src/train.py
Output: models/model.pkl and models/model_meta.json

The order follows the course scripts (classification_model.py, regression_model.py):
read data -> x / y -> transformers -> ColumnTransformer -> Pipeline
-> GridSearchCV -> classification_report -> pickle.
"""
import json
import os
import pickle
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import MODEL_CATEGORICAL, MODEL_NUMERIC, TEXT_COLUMN, build_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_FILE = os.environ.get("TRAIN_FILE", os.path.join(ROOT, "data", "sessions_train.csv"))
MODEL_DIR = os.path.join(ROOT, "models")
RANDOM_STATE = 42
MODEL_VERSION = "logreg-v1"


# ---------- 1. Preprocessing (same pattern as regression_model.py) ----------
def make_preprocessor():
    # Numeric: fill missing with the median, then put every column on the same scale.
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # Nominal: one column per value. handle_unknown="ignore" so a value never
    # seen in training (possible in the stream) does not crash scoring.
    nominal_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    # Permissions: bag of words, one 0/1 column per permission, split on ";".
    permission_vectorizer = CountVectorizer(token_pattern=r"[^;]+", binary=True)

    return ColumnTransformer(transformers=[
        ("num_features", num_transformer, MODEL_NUMERIC),
        ("nom_features", nominal_transformer, MODEL_CATEGORICAL),
        ("permission_features", permission_vectorizer, TEXT_COLUMN),
    ])


def make_model(classifier):
    return Pipeline(steps=[
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier),
    ])


# ---------- 2. Evaluation helpers ----------
def evaluate(name, model, x, y, cv, groups=None):
    """Out-of-fold scores: every session is scored by a model that did not train on it."""
    proba = cross_val_predict(model, x, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    result = {
        "pr_auc": round(average_precision_score(y, proba), 3),
        "roc_auc": round(roc_auc_score(y, proba), 3),
    }
    print("{:<45} PR-AUC {:.3f}   ROC-AUC {:.3f}".format(name, result["pr_auc"], result["roc_auc"]))
    return proba, result


def choose_threshold(y, proba):
    """Pick the threshold with the best F1 on the out-of-fold scores."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def main():
    # ---------- 3. Read data, split into x and y ----------
    data = pd.read_csv(TRAIN_FILE)
    target = "label"
    print("Rows: {}, suspicious: {} ({:.1%})".format(len(data), data[target].sum(), data[target].mean()))

    x = build_features(data)
    y = data[target].values
    groups = data["account_id"].values  # used to split by account

    # Instead of one train_test_split we use 5 folds split by account:
    # an account is either in train or in validation, never both.
    # This matches production, where the stream contains different accounts.
    group_cv = GroupKFold(n_splits=5)

    # ---------- 4. GridSearchCV (same idea as classification_model.py) ----------
    # One quick check of the regularisation strength C, not a tuning effort:
    # the result shows C barely matters, so time is better spent on the pipeline.
    # class_weight="balanced": only ~4% of sessions are suspicious, so mistakes
    # on the rare class count more during training.
    params = {"classifier__C": [0.01, 0.1, 1, 10]}
    grid = GridSearchCV(
        estimator=make_model(LogisticRegression(class_weight="balanced", max_iter=2000,
                                                random_state=RANDOM_STATE)),
        param_grid=params,
        scoring="average_precision",
        cv=group_cv,
        n_jobs=-1,
    )
    grid.fit(x, y, groups=groups)
    best_c = grid.best_params_["classifier__C"]
    print("\n--- GridSearchCV (split by account, scoring = PR-AUC) ---")
    for p, s in zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"]):
        print("C = {:<6} mean PR-AUC over folds {:.3f}".format(p["classifier__C"], s))
    print("Best C: {}".format(best_c))

    logreg = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)
    forest = RandomForestClassifier(n_estimators=200, class_weight="balanced", min_samples_leaf=5,
                                    random_state=RANDOM_STATE, n_jobs=-1)

    # ---------- 5. Compare: leaky random split vs split by account, LogReg vs RandomForest ----------
    print("\n--- Evaluation (5 folds, out-of-fold predictions) ---")
    random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _, random_result = evaluate("LogisticRegression, random split (leaky)", make_model(logreg), x, y, random_cv)
    proba, group_result = evaluate("LogisticRegression, split by account", make_model(logreg), x, y, group_cv, groups)
    _, rf_result = evaluate("RandomForest, split by account", make_model(forest), x, y, group_cv, groups)

    # PR-AUC per fold: shows how much the result depends on which accounts are held out.
    per_fold = []
    for train_idx, val_idx in group_cv.split(x, y, groups):
        per_fold.append({"positives": int(y[val_idx].sum()),
                         "pr_auc": round(average_precision_score(y[val_idx], proba[val_idx]), 3)})
    print("Per fold (split by account): " + ", ".join(
        "{} positives -> {:.3f}".format(f["positives"], f["pr_auc"]) for f in per_fold))

    # ---------- 6. Threshold + classification_report ----------
    threshold, precision, recall = choose_threshold(y, proba)
    print("\nChosen threshold (best F1, split by account): {:.3f}  precision {:.3f}  recall {:.3f}".format(
        threshold, precision, recall))
    print(classification_report(y, (proba >= threshold).astype(int), digits=3))

    # ---------- 7. Final model on all labelled data, then pickle ----------
    model = make_model(logreg)
    model.fit(x, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "threshold": threshold, "version": MODEL_VERSION}, f)

    meta = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(data)),
        "threshold": round(threshold, 4),
        "best_C": best_c,
        "evaluation": {
            "logreg_random_split": random_result,
            "logreg_split_by_account": group_result,
            "logreg_split_by_account_per_fold": per_fold,
            "random_forest_split_by_account": rf_result,
            "at_threshold": {"precision": round(precision, 3), "recall": round(recall, 3)},
        },
        "features": {"numeric": MODEL_NUMERIC, "categorical": MODEL_CATEGORICAL, "text": TEXT_COLUMN},
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved models/model.pkl and models/model_meta.json")


if __name__ == "__main__":
    main()
