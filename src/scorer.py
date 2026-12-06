"""Part 2: the stream consumer. Reads sessions as they arrive and scores them.

Flow for every new line in the log:
  parse JSON -> validate -> build_features() -> model -> write score
A record that cannot be scored goes to a dead letter file with the reason.
Nothing a single record contains can stop the loop.

Settings (environment variables):
  STREAM_LOG     log file to read           (default stream/sessions.jsonl)
  OUTPUT_DIR     where results are written  (default output)
  MODEL_PATH     trained model              (default models/model.pkl)
  BATCH_SIZE     max records scored at once (default 200)
  POLL_SECONDS   wait when no new data      (default 0.2)
  EXIT_AT_END    1 = stop at end-of-stream marker, 0 = keep waiting (default 1)
"""
import csv
import json
import os
import pickle
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from features import build_features, find_data_issues

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM_LOG = os.environ.get("STREAM_LOG", os.path.join(ROOT, "stream", "sessions.jsonl"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(ROOT, "output"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(ROOT, "models", "model.pkl"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "200"))
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "0.2"))
EXIT_AT_END = os.environ.get("EXIT_AT_END", "1") == "1"

SCORES_FILE = os.path.join(OUTPUT_DIR, "scores.csv")
DEAD_LETTER_FILE = os.path.join(OUTPUT_DIR, "dead_letter.jsonl")
OFFSET_FILE = os.path.join(OUTPUT_DIR, "scorer.offset")
SCORE_COLUMNS = ["session_id", "account_id", "event_ts", "risk_score", "is_suspicious",
                 "data_quality", "model_version", "scored_at"]


def log(message):
    print("[scorer] " + message, flush=True)


def load_model(path):
    """Load the trained artifact. Without a model there is nothing to score, so fail fast."""
    try:
        with open(path, "rb") as f:
            artifact = pickle.load(f)
        return artifact["model"], artifact["threshold"], artifact["version"]
    except Exception as error:  # missing file, wrong format, version mismatch...
        log("ERROR: cannot load model from {}: {}".format(path, error))
        log("Run `make train` first. Exiting without consuming the stream.")
        sys.exit(1)


class Scorer:
    def __init__(self, model, threshold, version):
        self.model = model
        self.threshold = threshold
        self.version = version
        self.scored = 0
        self.flagged = 0
        self.degraded = 0
        self.dead = 0

    # ----- one line from the log -> a record dict, or a dead letter -----
    def parse_line(self, line):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            self.dead_letter(line, "invalid_json_line")
            return None
        if not isinstance(record, dict):
            self.dead_letter(line, "not_a_json_object")
            return None
        if record.get("__end_of_stream__"):
            return record
        if not record.get("session_id"):
            # Without an id the score could not be joined back to anything.
            self.dead_letter(line, "missing_session_id")
            return None
        return record

    # ----- score a batch of records -----
    def score_batch(self, records):
        if not records:
            return []
        try:
            return self._score(records)
        except Exception as error:
            # Something unexpected broke the batch: retry one by one so a single
            # bad record cannot take its neighbours down with it.
            log("batch failed ({}), retrying records one by one".format(error))
            rows = []
            for record in records:
                try:
                    rows.extend(self._score([record]))
                except Exception as single_error:
                    self.dead_letter(json.dumps(record), "scoring_error: {}".format(single_error))
            return rows

    def _score(self, records):
        raw = pd.DataFrame(records)
        features = build_features(raw)
        risk = self.model.predict_proba(features)[:, 1]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        for record, score in zip(records, risk):
            issues = find_data_issues(record)
            is_suspicious = int(score >= self.threshold)
            rows.append({
                "session_id": record.get("session_id"),
                "account_id": record.get("account_id"),
                "event_ts": record.get("event_ts"),
                "risk_score": round(float(score), 6),
                "is_suspicious": is_suspicious,
                # Damaged records are still scored (the broken field is imputed),
                # but flagged so a downstream system can treat them with care.
                "data_quality": "ok" if not issues else "degraded:" + "|".join(issues),
                "model_version": self.version,
                "scored_at": now,
            })
            self.scored += 1
            self.flagged += is_suspicious
            self.degraded += bool(issues)
        return rows

    def dead_letter(self, raw_line, reason):
        self.dead += 1
        entry = {"reason": reason, "raw": raw_line.strip()[:2000],
                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(DEAD_LETTER_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def read_offset():
    try:
        with open(OFFSET_FILE) as f:
            return int(f.read().strip() or 0)
    except (FileNotFoundError, ValueError):
        return 0


def save_offset(offset):
    # Write to a temp file then rename, so a crash never leaves a half-written offset.
    tmp = OFFSET_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.write(str(offset))
    os.replace(tmp, OFFSET_FILE)


def append_scores(rows):
    new_file = not os.path.exists(SCORES_FILE)
    with open(SCORES_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model, threshold, version = load_model(MODEL_PATH)
    scorer = Scorer(model, threshold, version)
    offset = read_offset()
    log("model {} loaded (threshold {:.3f}), reading {} from byte {}".format(version, threshold, STREAM_LOG, offset))

    last_report = time.time()
    finished = False
    while not finished:
        if not os.path.exists(STREAM_LOG):
            time.sleep(POLL_SECONDS)
            continue
        if os.path.getsize(STREAM_LOG) < offset:
            log("log file is smaller than our offset (it was recreated), starting from 0")
            offset = 0

        records = []
        with open(STREAM_LOG, "r", encoding="utf-8") as f:
            f.seek(offset)
            while len(records) < BATCH_SIZE:
                line = f.readline()
                if not line.endswith("\n"):
                    break  # nothing new, or a line still being written: read it next time
                offset = f.tell()
                if not line.strip():
                    continue
                record = scorer.parse_line(line)
                if record is None:
                    continue
                if record.get("__end_of_stream__"):
                    finished = EXIT_AT_END
                    break
                records.append(record)

        if records:
            append_scores(scorer.score_batch(records))
        save_offset(offset)  # only after the scores are written (at-least-once)

        if time.time() - last_report > 2 or finished:
            behind_kb = max(os.path.getsize(STREAM_LOG) - offset, 0) / 1024
            log("scored {}, flagged {}, degraded {}, dead letters {}, behind by {:.0f} KB".format(
                scorer.scored, scorer.flagged, scorer.degraded, scorer.dead, behind_kb))
            last_report = time.time()
        if not records and not finished:
            time.sleep(POLL_SECONDS)

    log("end of stream. Results: {}".format(os.path.relpath(SCORES_FILE, ROOT)))


if __name__ == "__main__":
    main()
