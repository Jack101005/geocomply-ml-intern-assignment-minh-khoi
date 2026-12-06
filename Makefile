PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python
STAMP := $(VENV)/.installed

.PHONY: setup clean eda test train produce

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
