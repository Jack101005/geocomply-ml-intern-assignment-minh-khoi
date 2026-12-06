"""Print a short summary of the scored output (run after the pipeline)."""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(ROOT, "output"))

scores = pd.read_csv(os.path.join(OUTPUT_DIR, "scores.csv"))
print("Scored sessions : {}".format(len(scores)))
print("Flagged         : {} ({:.1%})".format(scores["is_suspicious"].sum(), scores["is_suspicious"].mean()))
print("Degraded input  : {}".format((scores["data_quality"] != "ok").sum()))
dead_file = os.path.join(OUTPUT_DIR, "dead_letter.jsonl")
dead = sum(1 for _ in open(dead_file)) if os.path.exists(dead_file) else 0
print("Dead letters    : {}".format(dead))
print("\nDegraded records (scored with imputed values):")
print(scores.loc[scores["data_quality"] != "ok", ["session_id", "risk_score", "data_quality"]].to_string(index=False))
print("\nTop 10 riskiest sessions:")
print(scores.nlargest(10, "risk_score")[["session_id", "account_id", "risk_score"]].to_string(index=False))
