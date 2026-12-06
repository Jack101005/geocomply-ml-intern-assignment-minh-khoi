"""Replays stream_sessions.csv as a live stream.

Each session is appended as one JSON line to an append-only log file
(stream/sessions.jsonl), like a producer writing to a Kafka topic.
Values are kept as raw strings: the producer does not validate anything,
just like a real upstream system would not.

Settings (environment variables):
  STREAM_FILE   input CSV            (default data/stream_sessions.csv)
  STREAM_LOG    log file to write    (default stream/sessions.jsonl)
  STREAM_RATE   sessions per second  (default 200, 0 = as fast as possible)
"""
import csv
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM_FILE = os.environ.get("STREAM_FILE", os.path.join(ROOT, "data", "stream_sessions.csv"))
STREAM_LOG = os.environ.get("STREAM_LOG", os.path.join(ROOT, "stream", "sessions.jsonl"))
STREAM_RATE = float(os.environ.get("STREAM_RATE", "200"))
END_MARKER = {"__end_of_stream__": True}


def main():
    os.makedirs(os.path.dirname(STREAM_LOG), exist_ok=True)
    delay = 1.0 / STREAM_RATE if STREAM_RATE > 0 else 0
    sent = 0
    # The file is already ordered by event_ts, so we replay it in file order.
    # (Sorting would push the records with a missing timestamp to one end.)
    with open(STREAM_FILE, newline="", encoding="utf-8") as src, open(STREAM_LOG, "w", encoding="utf-8") as log:
        for row in csv.DictReader(src):
            log.write(json.dumps(row) + "\n")
            log.flush()  # make the record visible to the consumer right away
            sent += 1
            if sent % 500 == 0:
                print("[producer] sent {} sessions".format(sent), flush=True)
            if delay:
                time.sleep(delay)
        log.write(json.dumps(END_MARKER) + "\n")
    print("[producer] done, sent {} sessions".format(sent), flush=True)


if __name__ == "__main__":
    main()
