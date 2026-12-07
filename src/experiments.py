"""Experiments: alternatives I tried and compared with the main model.

Every row is evaluated like train.py: 5-fold GroupKFold by account_id and
out-of-fold PR-AUC, unless the name says "random split". The second number is
PR-AUC on the sessions outside the 6 accounts that hold most positives, which
is where the main model is weakest. Nothing here changes models/model.pkl.

Run:  python src/experiments.py   (or: make experiments, under a minute)
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from features import build_features
from train import make_model, make_preprocessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANDOM_STATE = 42
NOISE_COLUMNS = ["noise_a", "noise_b", "noise_c"]

data = pd.read_csv(os.path.join(ROOT, "data", "sessions_train.csv"))
target = "label"
x = build_features(data)
for col in NOISE_COLUMNS:  # only used by experiment D, ignored elsewhere
    x[col] = data[col]
y = data[target].values
groups = data["account_id"].values
group_cv = GroupKFold(n_splits=5)
random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# The 6 accounts that hold most suspicious sessions (found in eda.py)
heavy = data.groupby("account_id")[target].sum().nlargest(6).index
outside = ~data["account_id"].isin(heavy).values


def logreg():
    return LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)


def boosting():
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=200,
                                          learning_rate=0.05, random_state=RANDOM_STATE)


def preprocessor(with_noise=False):
    pre = make_preprocessor()
    if with_noise:
        name, transformer, columns = pre.transformers[0]
        pre.transformers[0] = (name, transformer, columns + NOISE_COLUMNS)
    return pre


def dense(matrix):
    # HistGradientBoosting needs a dense matrix; CountVectorizer gives a sparse one.
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def boosting_model(with_noise=False):
    return Pipeline(steps=[("preprocessor", preprocessor(with_noise)),
                           ("dense", FunctionTransformer(dense)),
                           ("classifier", boosting())])


def oof(model, cv=group_cv):
    use_groups = groups if cv is group_cv else None
    return cross_val_predict(model, x, y, cv=cv, groups=use_groups, method="predict_proba")[:, 1]


def report(name, proba):
    print("{:<50} PR-AUC {:.3f}   outside the 6 heavy accounts {:.3f}".format(
        name, average_precision_score(y, proba), average_precision_score(y[outside], proba[outside])))


# ---------- A. The main model, as a reference ----------
report("A. Main: logistic regression", oof(make_model(logreg())))

# ---------- B. A tree model: no scaling needed, robust to outliers ----------
report("B. Gradient boosting", oof(boosting_model()))

# ---------- C. Unsupervised: anomaly detection trained on normal sessions only ----------
iso_scores = np.zeros(len(y))
for train_idx, val_idx in group_cv.split(x, y, groups):
    detector = Pipeline(steps=[("preprocessor", preprocessor()),
                               ("detector", IsolationForest(n_estimators=300, random_state=RANDOM_STATE))])
    normal = train_idx[y[train_idx] == 0]
    detector.fit(x.iloc[normal])
    iso_scores[val_idx] = -detector.score_samples(x.iloc[val_idx])  # higher = more unusual
report("C. Anomaly detection (IsolationForest)", iso_scores)

# ---------- D. Ablation: what if I had kept noise_a/b/c? ----------
noise_logreg = Pipeline(steps=[("preprocessor", preprocessor(with_noise=True)), ("classifier", logreg())])
report("D1. Logistic regression + noise, random split", oof(noise_logreg, random_cv))
report("D2. Logistic regression + noise", oof(noise_logreg))
report("D3. Gradient boosting + noise", oof(boosting_model(with_noise=True)))

# ---------- E. Ablation: what if I had removed outliers from training? ----------
handshake = x["handshake_ms"]
q1, q3 = handshake.quantile(0.25), handshake.quantile(0.75)
is_outlier = (handshake > q3 + 1.5 * (q3 - q1)).values
proba = np.zeros(len(y))
for train_idx, val_idx in group_cv.split(x, y, groups):
    keep = train_idx[~is_outlier[train_idx]]  # drop outliers from training only, still score everyone
    model = make_model(logreg()).fit(x.iloc[keep], y[keep])
    proba[val_idx] = model.predict_proba(x.iloc[val_idx])[:, 1]
report("E. Remove handshake_ms outliers before training", proba)
