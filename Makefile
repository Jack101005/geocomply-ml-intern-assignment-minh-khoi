PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup clean

# Create .venv and install the pinned libraries (only reruns when requirements.txt changes)
$(PY): requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

setup: $(PY)

clean:
	rm -rf stream output
