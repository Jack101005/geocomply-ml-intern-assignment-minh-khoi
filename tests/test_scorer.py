import json

import scorer as scorer_module
from scorer import Scorer, load_model

from test_features import GOOD


def make_scorer(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer_module, "DEAD_LETTER_FILE", str(tmp_path / "dead.jsonl"))
    model, threshold, version = load_model(scorer_module.MODEL_PATH)
    return Scorer(model, threshold, version)


def test_bad_lines_go_to_dead_letter_and_do_not_raise(tmp_path, monkeypatch):
    s = make_scorer(tmp_path, monkeypatch)
    assert s.parse_line("this is not json\n") is None
    assert s.parse_line("[1, 2, 3]\n") is None
    assert s.parse_line(json.dumps(dict(GOOD, session_id="")) + "\n") is None
    assert s.dead == 3
    assert len((tmp_path / "dead.jsonl").read_text().splitlines()) == 3


def test_malformed_record_is_scored_and_flagged(tmp_path, monkeypatch):
    s = make_scorer(tmp_path, monkeypatch)
    bad = dict(GOOD, session_id="s2", handshake_ms="N/A", sensor_payload='{"gyro":')
    rows = s.score_batch([GOOD, bad])
    assert [r["session_id"] for r in rows] == ["s1", "s2"]
    assert rows[0]["data_quality"] == "ok"
    assert rows[1]["data_quality"].startswith("degraded:")
    assert all(0.0 <= r["risk_score"] <= 1.0 for r in rows)


def test_unknown_category_does_not_crash(tmp_path, monkeypatch):
    s = make_scorer(tmp_path, monkeypatch)
    rows = s.score_batch([dict(GOOD, connection_type="satellite", client_ua="weird-ua")])
    assert len(rows) == 1
