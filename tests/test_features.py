import math

import pandas as pd

from features import (build_features, find_data_issues, normalize_permissions,
                      parse_client_ua, parse_sensor_payload)

GOOD = {
    "session_id": "s1", "account_id": "a1", "event_ts": "2026-10-04T05:24:22.173758Z",
    "sensor_payload": '{"gyro":{"mean":0.1,"var":0.5,"n":10},"mag":{"mean":0.2,"var":1.5,"n":20}}',
    "granted_permissions": "sms;camera", "client_ua": "OS_A GCApp v6.8.6 [stable]",
    "handshake_ms": "58.1", "retry_count": "1", "sensor_consistency": "0.9", "session_duration_s": "200",
    "scan_duration_ms": "400", "visible_network_count": "7", "battery_level": "", "storage_free_ratio": "0.4",
    "ram_used_ratio": "0.6", "process_count": "117", "step_ratio": "0.0003", "hour_of_day": "12",
    "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
}


def test_sensor_payload_good_and_truncated():
    assert parse_sensor_payload(GOOD["sensor_payload"]) == (2, 1.0, 30.0, 1)
    n, var_mean, reads, ok = parse_sensor_payload('{"gyro":{"mean":0.1,"va')
    assert ok == 0 and math.isnan(n) and math.isnan(var_mean)
    assert parse_sensor_payload(None)[3] == 0


def test_client_ua_three_formats_give_same_version():
    assert parse_client_ua("OS_A GCApp v6.8.6 [stable]") == ("bracket", 6.0, 8.0)
    assert parse_client_ua("gcapp-6.8.6-STABLE os_a") == ("dash", 6.0, 8.0)
    assert parse_client_ua("GCApp/6.8.6 (os_a; build=stable)") == ("slash", 6.0, 8.0)
    assert parse_client_ua("something else")[0] == "unknown"


def test_permissions_are_normalised():
    assert normalize_permissions("SMS; camera;;sms") == "camera;sms"
    assert normalize_permissions(float("nan")) == ""


def test_build_features_survives_malformed_values():
    bad = dict(GOOD, handshake_ms="N/A", retry_count="-", event_ts="", sensor_payload='{"gy')
    features = build_features(pd.DataFrame([GOOD, bad]))
    assert len(features) == 2
    assert math.isnan(features.loc[1, "handshake_ms"])
    assert features.loc[1, "time_of_day"] == "unknown"
    assert features.loc[1, "payload_ok"] == 0
    assert features.loc[0, "n_permissions"] == 2


def test_find_data_issues():
    assert find_data_issues(GOOD) == []
    bad = dict(GOOD, handshake_ms="N/A", event_ts="", sensor_payload="{")
    assert set(find_data_issues(bad)) == {"non_numeric_handshake_ms", "bad_timestamp", "bad_sensor_payload"}
