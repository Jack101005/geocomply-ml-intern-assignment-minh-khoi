PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python
STAMP := $(VENV)/.installed

.PHONY: setup clean eda test train produce run score summary experiments profile

# Create .venv and install the pinned libraries.
# The stamp file is touched after a successful install, so this only reruns
# when requirements.txt changes (.venv/bin/python is a symlink, so make
# cannot use its timestamp).
$(STAMP): requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	touch $(STAMP)

setup: $(STAMP)

clean:
	rm -rf stream output

# Look at the data before modelling
eda: $(STAMP)
	$(PY) src/eda.py

# Unit tests
test: $(STAMP)
	$(PY) -m pytest -q tests

# Train, evaluate and save models/model.pkl
train: $(STAMP)
	$(PY) src/train.py

# Replay the stream file into stream/sessions.jsonl
produce: $(STAMP)
	$(PY) src/producer.py

# The whole pipeline: start the scorer in the background, then the producer,
# wait for the scorer to reach the end-of-stream marker, then print a summary.
run: $(STAMP) clean
	$(PY) src/scorer.py & SCORER=$$!; \
	$(PY) src/producer.py; \
	wait $$SCORER
	$(PY) src/summary.py

# The consumer on its own (keeps waiting for new data; stop with Ctrl+C)
score: $(STAMP)
	EXIT_AT_END=0 $(PY) src/scorer.py

summary: $(STAMP)
	$(PY) src/summary.py

# Compare alternative models and ablations (does not change the model)
experiments: $(STAMP)
	$(PY) src/experiments.py

# Optional EDA report with ydata-profiling, in its own environment because it
# needs older library versions than the model. Writes reports/sessions_train_profile.html
PROFILE_VENV := .venv-profile
PROFILE_STAMP := $(PROFILE_VENV)/.installed

$(PROFILE_STAMP): requirements-profile.txt
	$(PYTHON) -m venv $(PROFILE_VENV)
	$(PROFILE_VENV)/bin/python -m pip install --upgrade pip
	$(PROFILE_VENV)/bin/python -m pip install -r requirements-profile.txt
	touch $(PROFILE_STAMP)

profile: $(PROFILE_STAMP)
	$(PROFILE_VENV)/bin/python src/profile_report.py
