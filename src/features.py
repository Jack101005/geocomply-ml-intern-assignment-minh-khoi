"""Feature engineering shared by training (train.py) and serving (scorer.py).

Both sides call build_features(), so a session is turned into features the
same way at training time and at scoring time (no training/serving skew).

Every parser here is defensive: a broken value becomes NaN (and later gets
imputed) instead of raising, because the live stream contains bad records.
"""
import json
import re

import numpy as np
import pandas as pd

# The numeric columns we feed to the model.
# noise_a / noise_b / noise_c are left out on purpose: noise_a is almost
# constant inside an account, so it acts like an account fingerprint and the
# model would memorise accounts instead of learning behaviour (see eda.py).
NUMERIC_COLUMNS = [
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
    "hour_of_day",
]
CATEGORICAL_COLUMNS = ["connection_type", "os_family", "app_build_channel"]

# Features created by build_features(), grouped by how train.py preprocesses them.
ENGINEERED_NUMERIC = [
    "sensor_consistency_missing", "battery_level_missing",
    "n_sensors", "sensor_var_mean", "sensor_reads_total", "payload_ok",
    "n_permissions",
    "ua_major", "ua_minor",
    "is_weekend",
]
ENGINEERED_CATEGORICAL = ["ua_format", "time_of_day"]
TEXT_COLUMN = "permissions_text"

MODEL_NUMERIC = NUMERIC_COLUMNS + ENGINEERED_NUMERIC
MODEL_CATEGORICAL = CATEGORICAL_COLUMNS + ENGINEERED_CATEGORICAL


# ---------- sensor_payload (JSON) ----------
def parse_sensor_payload(payload):
    """Summarise the sensor JSON into a few numbers.

    Returns (n_sensors, mean of variances, total readings, payload_ok).
    A truncated or invalid JSON gives NaN for the summaries and payload_ok = 0.
    """
    try:
        sensors = json.loads(payload)
        if not isinstance(sensors, dict):
            raise ValueError("payload is not a JSON object")
        variances = [float(s["var"]) for s in sensors.values()]
        reads = [float(s["n"]) for s in sensors.values()]
        var_mean = np.mean(variances) if variances else np.nan
        return len(sensors), var_mean, sum(reads), 1
    except (TypeError, ValueError, KeyError, AttributeError):
        return np.nan, np.nan, np.nan, 0


# ---------- granted_permissions (semicolon list) ----------
def normalize_permissions(value):
    """'camera;sms;' -> 'camera;sms' (sorted, lower case, no empty items)."""
    if not isinstance(value, str):
        return ""
    items = sorted({p.strip().lower() for p in value.split(";") if p.strip()})
    return ";".join(items)


def count_permissions(text):
    return len(text.split(";")) if text else 0


# ---------- client_ua (3 different formats) ----------
# The same information is written in 3 styles in the data:
#   "OS_A GCApp v6.8.6 [stable]"
#   "gcapp-5.9.5-STABLE os_a"
#   "GCApp/5.9.0 (os_a; build=stable)"
UA_FORMATS = [
    ("bracket", re.compile(r"^os_\w+ gcapp v\d+\.\d+\.\d+ \[\w+\]$")),
    ("dash", re.compile(r"^gcapp-\d+\.\d+\.\d+-\w+ os_\w+$")),
    ("slash", re.compile(r"^gcapp/\d+\.\d+\.\d+ \(os_\w+; build=\w+\)$")),
]
VERSION_PATTERN = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def parse_client_ua(ua):
    """Return (format name, major version, minor version)."""
    if not isinstance(ua, str):
        return "unknown", np.nan, np.nan
    text = ua.strip().lower()
    ua_format = "unknown"
    for name, pattern in UA_FORMATS:
        if pattern.match(text):
            ua_format = name
            break
    version = VERSION_PATTERN.search(text)
    if version is None:
        return ua_format, np.nan, np.nan
    return ua_format, float(version.group(1)), float(version.group(2))


# ---------- event_ts (ISO 8601, UTC) ----------
def time_of_day(hour):
    if pd.isna(hour):
        return "unknown"
    if hour < 6:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def build_features(raw):
    """Turn raw session rows (a DataFrame) into the model's input columns."""
    df = pd.DataFrame(index=raw.index)

    # 1. Numeric columns: text such as "N/A" or "-" becomes NaN.
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(raw.get(col), errors="coerce")
    df["sensor_consistency_missing"] = df["sensor_consistency"].isna().astype(int)
    df["battery_level_missing"] = df["battery_level"].isna().astype(int)

    # 2. Categorical columns, cleaned to lower case.
    for col in CATEGORICAL_COLUMNS:
        values = raw.get(col)
        df[col] = values.astype("string").str.strip().str.lower().fillna("unknown") if values is not None else "unknown"

    # 3. sensor_payload JSON -> 4 numbers.
    parsed = raw["sensor_payload"].apply(parse_sensor_payload)
    df["n_sensors"] = parsed.apply(lambda t: t[0])
    df["sensor_var_mean"] = parsed.apply(lambda t: t[1])
    df["sensor_reads_total"] = parsed.apply(lambda t: t[2])
    df["payload_ok"] = parsed.apply(lambda t: t[3])

    # 4. granted_permissions -> clean text (for CountVectorizer) + count.
    df[TEXT_COLUMN] = raw["granted_permissions"].apply(normalize_permissions)
    df["n_permissions"] = df[TEXT_COLUMN].apply(count_permissions)

    # 5. client_ua -> format + version.
    ua = raw["client_ua"].apply(parse_client_ua)
    df["ua_format"] = ua.apply(lambda t: t[0])
    df["ua_major"] = ua.apply(lambda t: t[1])
    df["ua_minor"] = ua.apply(lambda t: t[2])

    # 6. event_ts -> time of day (UTC) and weekend flag.
    ts = pd.to_datetime(raw["event_ts"], utc=True, errors="coerce", format="ISO8601")
    df["time_of_day"] = ts.dt.hour.apply(time_of_day)
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float).where(ts.notna())

    return df


def find_data_issues(record):
    """List what is wrong with one raw record (a dict). Empty list = clean."""
    issues = []
    if not record.get("event_ts") or pd.isna(pd.to_datetime(record.get("event_ts"), utc=True, errors="coerce")):
        issues.append("bad_timestamp")
    if parse_sensor_payload(record.get("sensor_payload"))[3] == 0:
        issues.append("bad_sensor_payload")
    for col in NUMERIC_COLUMNS:
        value = record.get(col)
        if value in (None, ""):
            continue  # an empty cell is a normal missing value, not corruption
        try:
            float(value)
        except (TypeError, ValueError):
            issues.append("non_numeric_" + col)
    return issues
