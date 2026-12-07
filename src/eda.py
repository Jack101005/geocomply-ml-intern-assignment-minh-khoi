"""Step 1 of the pipeline: look at the training data before building anything.

Every finding printed here drives a choice later (see README).
Run:  python src/eda.py
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = pd.read_csv(os.path.join(ROOT, "data", "sessions_train.csv"))
target = "label"

# 1. Types and missing values
print("1. Rows {}, columns {}".format(data.shape[0], data.shape[1]))
print(data.info())

# 2. How rare is the suspicious class?
print("\n2. Label balance")
print(data[target].value_counts())
print("Suspicious rate: {:.1%}".format(data[target].mean()))

# 3. Who do the suspicious sessions belong to?
print("\n3. Suspicious sessions per account")
per_account = data.groupby("account_id")[target].agg(["sum", "size", "mean"]).sort_values("sum", ascending=False)
print(per_account.head(8))
top6 = per_account["sum"].head(6).sum()
print("Top 6 of {} accounts hold {} of {} suspicious sessions ({:.0%})".format(
    len(per_account), top6, data[target].sum(), top6 / data[target].sum()))

# 4. Does a column identify the account? Compare its spread inside one account
#    with its spread between accounts.
print("\n4. Spread inside an account vs between accounts")
for col in ["noise_a", "noise_b", "noise_c", "handshake_ms"]:
    inside = data.groupby("account_id")[col].std().mean()
    between = data.groupby("account_id")[col].mean().std()
    print("{:<14} inside {:8.3f}   between {:8.3f}".format(col, inside, between))

# 5. Outliers: are they errors or signal? (1.5 x IQR rule)
print("\n5. Outliers (IQR rule) and how suspicious they are")
numeric = ["handshake_ms", "session_duration_s", "scan_duration_ms", "step_ratio", "process_count"]
for col in numeric:
    values = pd.to_numeric(data[col], errors="coerce")
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    is_outlier = (values < q1 - 1.5 * (q3 - q1)) | (values > q3 + 1.5 * (q3 - q1))
    print("{:<20} skew {:5.2f}   outliers {:5.1%}   suspicious among outliers {:5.1%}".format(
        col, values.skew(), is_outlier.mean(), data.loc[is_outlier, target].mean()))

# 6. Categorical columns: values and suspicious rate per value
print("\n6. Categorical columns")
for col in ["connection_type", "os_family", "app_build_channel"]:
    print(data.groupby(col)[target].agg(["mean", "size"]).round(3), "\n")

# 7. Median of a few numeric columns by label
print("7. Median by label")
print(data.groupby(target)[["handshake_ms", "retry_count", "sensor_consistency", "process_count"]].median())

# 8. Suspicious rate by engineered feature (needs features.py)
from features import build_features  # noqa: E402

features = build_features(data)
features[target] = data[target]
print("\n8. Suspicious rate by engineered feature")
for col in ["n_sensors", "n_permissions", "ua_major", "time_of_day"]:
    print(features.groupby(col)[target].agg(["mean", "size"]).round(3), "\n")

# 9. Correlation of each numeric feature with the target, before any model.
#    Pearson measures a straight-line relation; Spearman uses ranks, so it also
#    catches relations that only go one way (monotonic) and is less affected by outliers.
#    With a 0/1 target, Pearson is the point-biserial correlation.
from features import MODEL_NUMERIC  # noqa: E402

numeric_features = features[MODEL_NUMERIC].apply(pd.to_numeric, errors="coerce")
numeric_features = numeric_features.loc[:, numeric_features.nunique() > 1]  # drop constant columns
corr_target = pd.DataFrame({
    "pearson": numeric_features.corrwith(data[target]),
    "spearman": numeric_features.corrwith(data[target], method="spearman"),
}).round(3)
corr_target = corr_target.reindex(corr_target["spearman"].abs().sort_values(ascending=False).index)
print("\n9. Correlation with the target (sorted by |Spearman|)")
print(corr_target.head(10))

# 10. Multicollinearity: are some features near copies of each other?
#     a) feature pairs with |Spearman| > 0.5
#     b) VIF (variance inflation factor) = 1 / (1 - R^2), where R^2 comes from
#        predicting one feature from all the others. Rule of thumb: VIF > 5 is a warning, > 10 is a problem.
from sklearn.linear_model import LinearRegression  # noqa: E402

print("\n10. Multicollinearity")
pair_corr = numeric_features.corr(method="spearman").abs()
cols = list(pair_corr.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        if pair_corr.iloc[i, j] > 0.5:
            print("{:<20} {:<20} Spearman {:.2f}".format(cols[i], cols[j], pair_corr.iloc[i, j]))

filled = numeric_features.fillna(numeric_features.median())
filled = (filled - filled.mean()) / filled.std()
vif = {}
for col in filled.columns:
    others = filled.drop(columns=col)
    r2 = LinearRegression().fit(others, filled[col]).score(others, filled[col])
    vif[col] = 1 / (1 - r2)
vif = pd.Series(vif).sort_values(ascending=False).round(2)
print("\nHighest VIF:")
print(vif.head(6))
print("Max VIF {:.2f}: {}".format(vif.max(), "no multicollinearity problem" if vif.max() < 5 else "check these features"))
