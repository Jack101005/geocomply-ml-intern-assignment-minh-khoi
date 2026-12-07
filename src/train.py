"""Part 1: train the model and evaluate it on accounts it has never seen.

Run:  python src/train.py
Output: models/model.pkl and models/model_meta.json

Steps: read data -> features -> ColumnTransformer + model in one Pipeline
-> account-grouped CV -> threshold -> final fit -> save with joblib.
"""
import json
import os
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import MODEL_CATEGORICAL, MODEL_NUMERIC, TEXT_COLUMN, build_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_FILE = os.environ.get("TRAIN_FILE", os.path.join(ROOT, "data", "sessions_train.csv"))
MODEL_DIR = os.path.join(ROOT, "models")
RANDOM_STATE = 42
MODEL_VERSION = "logreg-v1"


# ---------- 1. Preprocessing ----------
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


def full_metrics(y, proba, threshold, folds):
    """Every metric at one threshold, plus ROC-AUC and PR-AUC computed two ways.

    pooled:   one curve over all out-of-fold scores together (what the README tables use)
    per fold: one curve per held-out fold, then mean and std (shows how stable it is)
    """
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    roc_folds = [roc_auc_score(y[idx], proba[idx]) for idx in folds]
    pr_folds = [average_precision_score(y[idx], proba[idx]) for idx in folds]
    return {
        "threshold": round(threshold, 3),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "accuracy": round(accuracy_score(y, pred), 3),
        "precision": round(precision_score(y, pred), 3),          # of the flagged sessions, how many are suspicious
        "recall_sensitivity": round(recall_score(y, pred), 3),    # of the suspicious sessions, how many we flag
        "specificity": round(tn / (tn + fp), 3),                   # of the normal sessions, how many we leave alone
        "npv": round(tn / (tn + fn), 3),                           # of the sessions we leave alone, how many are normal
        "f1": round(f1_score(y, pred), 3),
        "roc_auc_pooled": round(roc_auc_score(y, proba), 3),
        "roc_auc_per_fold_mean": round(float(np.mean(roc_folds)), 3),
        "roc_auc_per_fold_std": round(float(np.std(roc_folds)), 3),
        "pr_auc_pooled": round(average_precision_score(y, proba), 3),
        "pr_auc_per_fold_mean": round(float(np.mean(pr_folds)), 3),
        "pr_auc_per_fold_std": round(float(np.std(pr_folds)), 3),
    }


def print_metrics_table(results):
    names = list(results)
    rows = ["threshold", "accuracy", "precision", "recall_sensitivity", "specificity", "npv", "f1",
            "roc_auc_pooled", "roc_auc_per_fold_mean", "roc_auc_per_fold_std",
            "pr_auc_pooled", "pr_auc_per_fold_mean", "pr_auc_per_fold_std"]
    print("{:<24}".format("") + "".join("{:>16}".format(n) for n in names))
    for r in rows:
        print("{:<24}".format(r) + "".join("{:>16.3f}".format(results[n][r]) for n in names))
    for n in names:
        print("{} confusion matrix: {}".format(n, results[n]["confusion_matrix"]))


def simplest_within(tolerance):
    """refit rule for GridSearchCV: among the candidates whose mean score is within
    `tolerance` of the best, keep the simplest one (L2 before L1, then the smallest C,
    which is the strongest regularisation). Differences smaller than this are noise."""
    def pick(cv_results):
        scores = np.asarray(cv_results["mean_test_score"])
        close = np.where(scores >= scores.max() - tolerance)[0]
        params = cv_results["params"]
        return int(min(close, key=lambda i: (params[i]["classifier__l1_ratio"], params[i]["classifier__C"])))
    return pick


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

    # ---------- 4. GridSearchCV: tune both models on the same account folds ----------
    # LogisticRegression parameters:
    #   C         = 1 / regularisation strength. Small C keeps the weights small (simpler model).
    #   l1_ratio  = 0 is an L2 penalty (shrinks all weights), 1 is an L1 penalty (can set weights to 0).
    #               L1 needs the "saga" solver; L2 uses the default "lbfgs".
    #   class_weight="balanced": only ~4% of sessions are suspicious, so mistakes on
    #               the rare class count about 23 times more (14,722 / 646) during training.
    #   max_iter  = enough iterations for the solver to converge.
    c_values = [0.01, 0.1, 1, 10]
    logreg_grid = GridSearchCV(
        estimator=make_model(LogisticRegression(class_weight="balanced", max_iter=5000,
                                                random_state=RANDOM_STATE)),
        param_grid=[
            {"classifier__solver": ["lbfgs"], "classifier__l1_ratio": [0.0], "classifier__C": c_values},
            {"classifier__solver": ["saga"], "classifier__l1_ratio": [1.0], "classifier__C": c_values},
        ],
        scoring="average_precision",
        cv=group_cv,
        refit=simplest_within(0.005),
        n_jobs=-1,
    )
    logreg_grid.fit(x, y, groups=groups)
    print("\n--- GridSearchCV LogisticRegression (split by account, mean PR-AUC over folds) ---")
    for p, sc in zip(logreg_grid.cv_results_["params"], logreg_grid.cv_results_["mean_test_score"]):
        print("{:<3} C = {:<6} {:.3f}".format("L1" if p["classifier__l1_ratio"] else "L2", p["classifier__C"], sc))
    best = logreg_grid.cv_results_["params"][logreg_grid.best_index_]
    best_c, best_penalty = best["classifier__C"], ("L1" if best["classifier__l1_ratio"] else "L2")
    print("Kept: {} C = {} (simplest candidate within 0.005 of the best score)".format(best_penalty, best_c))

    # RandomForestClassifier parameters:
    #   n_estimators     = number of trees (more is more stable, slower)
    #   max_depth        = how deep one tree can grow (None = until leaves are pure)
    #   min_samples_leaf = minimum sessions in a leaf (bigger = smoother, less memorising)
    #   max_features     = share of features each split may look at (more randomness = less correlated trees)
    forest_grid = GridSearchCV(
        estimator=make_model(RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                    random_state=RANDOM_STATE, n_jobs=1)),
        param_grid={"classifier__max_depth": [None, 8],
                    "classifier__min_samples_leaf": [5, 20],
                    "classifier__max_features": ["sqrt", 0.3]},
        scoring="average_precision",
        cv=group_cv,
        n_jobs=-1,
    )
    forest_grid.fit(x, y, groups=groups)
    print("\n--- GridSearchCV RandomForest (split by account, mean PR-AUC over folds) ---")
    for p, sc in zip(forest_grid.cv_results_["params"], forest_grid.cv_results_["mean_test_score"]):
        print("max_depth {:<5} min_samples_leaf {:<3} max_features {:<5} {:.3f}".format(
            str(p["classifier__max_depth"]), p["classifier__min_samples_leaf"], str(p["classifier__max_features"]), sc))
    forest_params = {k.replace("classifier__", ""): v for k, v in forest_grid.best_params_.items()}
    print("Best: {}".format(forest_params))

    logreg = LogisticRegression(C=best_c, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE,
                                **({"solver": "saga", "l1_ratio": 1.0} if best_penalty == "L1" else {}))
    forest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE,
                                    n_jobs=-1, **forest_params)

    # ---------- 5. Compare: leaky random split vs split by account, LogReg vs RandomForest ----------
    print("\n--- Evaluation (5 folds, out-of-fold predictions) ---")
    random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _, random_result = evaluate("LogisticRegression, random split (leaky)", make_model(logreg), x, y, random_cv)
    proba, group_result = evaluate("LogisticRegression, split by account", make_model(logreg), x, y, group_cv, groups)
    rf_proba, rf_result = evaluate("RandomForest (tuned), split by account", make_model(forest), x, y, group_cv, groups)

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

    # ---------- 6b. All metrics side by side, each model at its own best-F1 threshold ----------
    folds = [val_idx for _, val_idx in group_cv.split(x, y, groups)]
    rf_threshold = choose_threshold(y, rf_proba)[0]
    metrics = {
        "LogisticRegression": full_metrics(y, proba, threshold, folds),
        "RandomForest": full_metrics(y, rf_proba, rf_threshold, folds),
    }
    print("--- All metrics (split by account, out of fold) ---")
    print_metrics_table(metrics)

    # ---------- 7. Final model on all labelled data, then save it ----------
    # joblib.dump is pickle underneath, but it stores the large numpy arrays inside a
    # fitted Pipeline more efficiently, and it is what scikit-learn recommends.
    # The whole Pipeline is saved (imputers, scaler, encoders, vectorizer, model), so at
    # inference the scorer only calls model.predict_proba on raw features: the saved
    # Pipeline transforms them exactly as in training (transform, never fit again).
    model = make_model(logreg)
    model.fit(x, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "version": MODEL_VERSION},
                os.path.join(MODEL_DIR, "model.pkl"))

    meta = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(data)),
        "threshold": round(threshold, 4),
        "best_C": best_c,
        "penalty": best_penalty,
        "random_forest_params": forest_params,
        "evaluation": {
            "logreg_random_split": random_result,
            "logreg_split_by_account": group_result,
            "logreg_split_by_account_per_fold": per_fold,
            "random_forest_split_by_account": rf_result,
            "at_threshold": {"precision": round(precision, 3), "recall": round(recall, 3)},
            "all_metrics": metrics,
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
