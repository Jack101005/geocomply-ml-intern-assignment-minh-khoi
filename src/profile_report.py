"""EDA report with ydata-profiling (optional, separate environment).

ydata-profiling pins older versions of scipy than the model needs, so it lives in
its own virtual environment (.venv-profile) and never touches the model's .venv.

Run:  make profile
Output: reports/sessions_train_profile.html
"""
import os

import pandas as pd
from ydata_profiling import ProfileReport

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = pd.read_csv(os.path.join(ROOT, "data", "sessions_train.csv"))

# The raw columns only: this report is about the data as it was given to me.
report = ProfileReport(
    data,
    title="sessions_train.csv: EDA report",
    correlations={"pearson": {"calculate": True}, "spearman": {"calculate": True}},
    interactions={"continuous": False},   # pairwise scatter plots are slow and not needed here
    samples={"head": 5, "tail": 0},
    vars={"cat": {"words": False}, "text": {"words": False}},  # word clouds fail on JSON and id columns
)
os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
out = os.path.join(ROOT, "reports", "sessions_train_profile.html")
report.to_file(out)
print("Saved " + os.path.relpath(out, ROOT))
