# Suspicious session scoring: model + streaming pipeline

I trained a logistic regression model that gives every session a risk score, and built a small streaming pipeline around it. The pipeline replays `stream_sessions.csv` as a live stream, scores each session as it arrives, and keeps running when a record is broken.

## How to run

**I built and tested this with Python 3.12** on macOS. You need `python3.12`, `make` and internet access for `pip`. Nothing else: no Docker, no database, no Java.

```bash
git clone https://github.com/Jack101005/geocomply-ml-intern-assignment-minh-khoi.git
cd geocomply-ml-intern-assignment-minh-khoi
make setup     # creates .venv and installs the pinned versions in requirements.txt (1 to 3 minutes, first time only)
make run       # replays the stream and scores it (about 25 seconds)
```

If your Python 3.12 has another name, pass it in: `make setup PYTHON=python3`. The trained model (`models/model.pkl`) is committed, so **you do not need to retrain anything**.

**What you should see:** the producer and the scorer print progress side by side, then a summary.

```
[producer] sent 4000 sessions
[scorer] scored 4066, flagged 201, degraded 8, dead letters 0, behind by 2 KB
[producer] done, sent 4430 sessions
[scorer] scored 4430, flagged 212, degraded 8, dead letters 0, behind by 0 KB
[scorer] end of stream. Results: output/scores.csv
Scored sessions : 4430
Flagged         : 212 (4.8%)
Degraded input  : 8
Dead letters    : 0
```

The scored output is `output/scores.csv` with the columns `session_id, account_id, event_ts, risk_score, is_suspicious, data_quality, model_version, scored_at`. Lines that could not be scored at all go to `output/dead_letter.jsonl` with the reason.

| Command | What it does |
| :--- | :--- |
| `make setup` | Create `.venv` and install the pinned dependencies (also runs automatically before any other target) |
| `make run` | Clean old output, start the scorer, replay the stream, print a summary |
| `make eda` | Print the data checks that drove my modelling choices |
| `make train` | Re-evaluate and retrain, overwriting `models/model.pkl` and `models/model_meta.json` (about 20 seconds) |
| `make test` | Unit tests: feature parsers, bad lines, broken fields, unknown categories |
| `make produce` / `make score` | The two halves separately, in two terminals; the scorer then keeps waiting for new data (Ctrl+C to stop) |
| `make summary` | Summarise `output/scores.csv` again |
| `make clean` | Delete `stream/` and `output/` |

Settings are environment variables with defaults relative to the project folder:

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `STREAM_RATE` | 200 | Sessions per second the producer sends (`0` = as fast as possible) |
| `BATCH_SIZE` | 200 | Max sessions the scorer reads and scores at once |
| `POLL_SECONDS` | 0.2 | How long the scorer waits when there is no new data |
| `EXIT_AT_END` | 1 | `1` = stop at the end-of-stream marker, `0` = keep waiting |
| `STREAM_FILE`, `STREAM_LOG`, `OUTPUT_DIR`, `MODEL_PATH` | paths inside the repo | Where to read and write |

Example: `STREAM_RATE=50 make run`.

## The model

### What I looked at first (`src/eda.py`, `make eda`)

Before building anything I checked who the suspicious sessions belong to and how the columns behave. Four findings shaped everything after:

1. **Labels sit in a few accounts.** 6 of 140 accounts hold 583 of the 646 suspicious sessions (90%), and inside each of those accounts 86 to 92% of sessions are suspicious. The stream contains *different* accounts. So the real question is "does this work on accounts it has never seen?", and a random row split would answer an easier question.
2. **`noise_a` is an account fingerprint.** Its spread between accounts (std 1.72) is about four times its spread inside one account (0.45), so it mostly tells you *which account* a session comes from. A model could use it to recognise the 6 bad accounts instead of learning behaviour. I dropped `noise_a`, `noise_b` and `noise_c`.
3. **Outliers are signal, not noise.** About 6% of `handshake_ms` values are outliers by the 1.5 x IQR rule, and 46% of those sessions are suspicious against 4.2% overall. Removing outliers would remove fraud, so I kept them.
4. **The strongest raw signals** are `handshake_ms` (median 221 vs 58 ms), `sensor_consistency` (0.18 vs 0.86) and `retry_count` (3 vs 1).

### What I did to the four raw columns (`src/features.py`)

| Column | Problem | What I extracted | Why |
| :--- | :--- | :--- | :--- |
| `sensor_payload` | JSON string, a different set of sensors each time | number of sensors, mean variance, total readings, `payload_ok` flag | Fewer sensors reporting is more suspicious: 23% with 1 sensor vs 0.4% with 8 |
| `granted_permissions` | `;`-separated list, any order and case | cleaned sorted list, one 0/1 column per permission (`CountVectorizer`), count | Risk rises with the number of permissions: 0.8% with 1 vs 23% with 9 |
| `client_ua` | same information written in 3 formats | format name, major and minor app version (regex) | Versions differ a lot: 0.5% suspicious on 3.x vs 10% on 6.x |
| `event_ts` | ISO 8601 string | time of day bucket (UTC), weekend flag | Weak signal, kept because it is cheap |

Before imputing, I add a 0/1 "was missing" flag for `sensor_consistency` and `battery_level`, so the model can learn whether missingness itself means something. Every parser turns a broken value into NaN instead of raising an error. That is what lets the same code run on the dirty stream.

### Preprocessing and model

Everything that learns from data lives in one scikit-learn `Pipeline`:

1. Numbers: median imputation, then `StandardScaler`.
2. Categories: most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")`, so a value never seen in training does not crash scoring.
3. Permissions: binary `CountVectorizer`.
4. `LogisticRegression(class_weight="balanced")`, because only 4.2% of sessions are positive.

Because imputation, scaling and encoding are inside the Pipeline, cross-validation refits them on each training fold only, so nothing leaks from validation into training. The parsing in `features.py` works row by row and learns nothing, so it is safe to run before the split. The whole fitted Pipeline is pickled into one file, so training and serving cannot drift apart.

### How I evaluated it, and why

I used **5-fold GroupKFold by `account_id`**: an account is never in training and validation at the same time, which is what the stream looks like (new accounts). I report **PR-AUC** because with 4.2% positives, accuracy and ROC-AUC look good almost by default; predicting "not suspicious" for everyone already gives 95.8% accuracy.

| Setup | PR-AUC | ROC-AUC |
| :--- | :---: | :---: |
| Logistic regression, random row split (leaky) | 0.922 | 0.987 |
| **Logistic regression, split by account** | **0.914** | **0.987** |
| Random forest, split by account | 0.873 | 0.983 |

I kept logistic regression. It holds up better on unseen accounts, it is fast, and every coefficient can be explained. The random forest is more flexible and drops more when whole accounts are held out, which suggests it learns account-specific patterns.

I ran `GridSearchCV` over `C` in {0.01, 0.1, 1, 10} once, on the same account folds. The score barely moved (0.596 to 0.598 mean per-fold PR-AUC), so I stopped tuning: the limit is the data, not the hyperparameters.

The decision threshold (0.919) is the one with the best F1 on the out-of-fold scores, giving precision 0.92 and recall 0.81. It is high because `class_weight="balanced"` pushes scores up. The ranking (`risk_score`) is what matters; the threshold is a business choice and can be lowered if missing fraud costs more than extra alerts (around 0.7 gives recall 0.91 at precision 0.70).

### Expected performance on new data

If new suspicious sessions look like the training ones: around **0.85 to 0.90 PR-AUC**, and about **80% recall at 90% precision**. If they come from a new kind of attacker, expect much less (see below).

### What I am least confident about

**Almost all positives come from 6 accounts.** Out of fold, the model catches 87% of the suspicious sessions inside those accounts but only **17% (11 of 63)** of the scattered suspicious sessions in the other 134 accounts. In other words it has learned "sessions that look like those 6 accounts", and it will probably miss a new kind of attack.

The per-fold scores show the same thing:

| Fold | Suspicious sessions held out | PR-AUC |
| :---: | :---: | :---: |
| 1 | 10 | 0.080 |
| 2 | 226 | 0.961 |
| 3 | 209 | 0.951 |
| 4 | 188 | 0.948 |
| 5 | 13 | 0.051 |

Folds that hold out a heavy account score about 0.95; folds that do not score under 0.10. The pooled 0.914 is mostly the heavy accounts, and six accounts are too few for a reliable estimate.

## The pipeline

```mermaid
flowchart LR
    subgraph train ["Training: make train"]
        csv1[("sessions_train.csv")] --> feat1["features.py"] --> fit["Pipeline + LogisticRegression<br/>GroupKFold by account"] --> pkl[("models/model.pkl")]
    end
    subgraph stream ["Streaming: make run"]
        csv2[("stream_sessions.csv")] --> prod["producer.py<br/>replays rows"] -->|"append JSON lines"| log[("stream/sessions.jsonl")]
        log -->|"read from saved offset,<br/>batches of 200"| scorer["scorer.py"]
        scorer --> ok{"Line readable?"}
        ok -->|"no"| dlq[("output/dead_letter.jsonl")]
        ok -->|"yes"| score["features.py + model<br/>broken fields imputed,<br/>flagged degraded"]
        score --> out[("output/scores.csv")]
        out -->|"then save"| off[("output/scorer.offset")]
    end
    pkl -->|"loaded once at start"| scorer
```

### Why I chose this design

I used an **append-only log file and a polling worker** instead of Kafka or Redis. It keeps the parts that matter: a producer and a consumer in separate processes, an ordered log, a saved consumer offset so a restart resumes where it stopped, micro-batching, and a dead-letter output. And it runs anywhere with only Python, which was the main requirement for whoever runs it.

It maps one to one onto Kafka:

| Kafka | This repo |
| :--- | :--- |
| Topic (one partition) | `stream/sessions.jsonl` |
| Committed consumer offset | `output/scorer.offset` |
| Dead-letter topic | `output/dead_letter.jsonl` |
| Consumer lag | `behind by N KB` in the scorer log |

**What I traded away:** one partition and one consumer, so no horizontal scaling; the log lives on one disk; and polling every 0.2 s instead of push.

**With more time, or at 100x the volume,** I would move to Kafka partitioned by `account_id` (so one account's sessions stay in order), run several scorer instances in one consumer group, write scores to a database or an output topic, and add per-account streaming features (session rate, number of devices per account), which this setup cannot hold. The scoring code itself (`features.py` + `model.pkl`) would not change; only the reading and writing would.

### How the model gets from training into the pipeline

`make train` fits the full Pipeline on all labelled data and pickles it, together with the threshold and a version string, into `models/model.pkl`. It also writes `models/model_meta.json` (metrics, feature list, Python and scikit-learn versions). The scorer loads the pickle once at start. Both sides import the same `features.py`. Because a pickle is tied to the library version, `requirements.txt` pins every package exactly.

### Behaviour under failure

| Situation | What happens |
| :--- | :--- |
| A field is broken (truncated JSON, missing timestamp, `N/A` or `-` in a number) | The field becomes NaN and is imputed. The session **is still scored** and marked `data_quality=degraded:<issues>`. All 8 such records in the given stream are handled this way |
| The whole line is unusable (not JSON, not an object, no `session_id`) | Written to `dead_letter.jsonl` with the reason; the loop continues |
| A batch raises something unexpected | The batch is retried record by record, so only the culprit goes to the dead-letter file |
| The model cannot be loaded | The scorer exits with code 1 and a clear message, **without** consuming the stream. Nothing is lost: once the model is fixed, a restart picks up from the saved offset |
| The scorer crashes or is restarted | It resumes from `scorer.offset`. The offset is saved only after the scores are written (at-least-once), so a crash in between can duplicate a few rows but never lose one; `session_id` lets downstream deduplicate |
| The consumer falls behind | It keeps reading in batches and logs how far behind it is. Nothing is dropped, because the log is the buffer. In my runs it stayed under 6 KB behind |

`make test` covers the parsers, dead letters, broken fields and unknown categories. I also checked by hand:

1. A missing model file: the scorer stops with exit code 1.
2. Three garbage lines injected into the log: 3 dead letters, 4,430 sessions still scored.
3. Killing the scorer mid-stream and restarting it: 4,430 rows, 4,430 unique sessions.

### Before this could run in production

1. A real broker (Kafka) with replication, and several scorer replicas.
2. Monitoring and alerts on flag rate, share of degraded records, dead letters and consumer lag.
3. Drift checks against `model_meta.json`, and a retraining loop once confirmed labels come back. This is also how I would fix the weakness on new kinds of attackers.
4. Schema validation upstream, and a versioned model registry with rollback.
5. Idempotent writes to the real output store (deduplicate on `session_id`).

## Assumptions

1. The stream file is already in arrival order, so the producer replays it in file order. Sorting by `event_ts` would move the records with a missing timestamp to one end.
2. A record with damaged fields should still get a score rather than be dropped, since the task asks for a score for each session.
3. `hour_of_day` matches the UTC hour of `event_ts` in only 4% of rows, and the difference is spread evenly, so it is not a simple time-zone shift. I keep both as they are and do not assume which one is right.

## Project layout

```
data/            the two CSV files from the assignment
src/eda.py       the data checks behind my choices (make eda)
src/features.py  feature engineering shared by training and serving
src/train.py     evaluation + final model -> models/
src/producer.py  replays the CSV into stream/sessions.jsonl
src/scorer.py    the consumer that scores the stream
src/summary.py   prints a summary of output/scores.csv
tests/           unit tests (make test)
models/          model.pkl and model_meta.json (committed)
```

## Use of AI tools

I used an AI assistant while building this, as the brief allows. The approach, the evaluation choices and the trade-offs are mine, and I can walk through any part of the code.
