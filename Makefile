INPUT ?= stream_sessions.csv
TRAIN_INPUT ?= sessions_train.csv
STATE ?= outputs/replay.sqlite3

ifeq ($(OS),Windows_NT)
PYTHON ?= python
VENV_PYTHON := .venv/Scripts/python.exe
else
PYTHON ?= python3.11
VENV_PYTHON := .venv/bin/python
endif

.PHONY: setup test replay verify report experiments sensor-analysis history-analysis telemetry-analysis string-ablation

setup:
	"$(PYTHON)" -m venv .venv
	"$(VENV_PYTHON)" -m pip install -r requirements.txt -e .

test:
	"$(VENV_PYTHON)" -m unittest discover -s tests -v

replay:
	"$(VENV_PYTHON)" -m session_risk.replay --input "$(INPUT)" --state "$(STATE)"

verify:
	"$(VENV_PYTHON)" -m session_risk.verify --input "$(INPUT)"

report:
	"$(VENV_PYTHON)" -m pip install -r requirements-evaluation.txt
	"$(VENV_PYTHON)" -m session_risk.train --input "$(TRAIN_INPUT)" --report-dir reports --config artifacts/model_config.json

experiments:
	"$(VENV_PYTHON)" -m pip install -r requirements-evaluation.txt
	"$(VENV_PYTHON)" -m session_risk.analysis.experiments --input "$(TRAIN_INPUT)"

sensor-analysis:
	"$(VENV_PYTHON)" -m pip install -r requirements-evaluation.txt
	"$(VENV_PYTHON)" -m session_risk.analysis.sensors --input "$(TRAIN_INPUT)"

history-analysis:
	"$(VENV_PYTHON)" -m pip install -r requirements-evaluation.txt
	"$(VENV_PYTHON)" -m session_risk.analysis.history --input "$(TRAIN_INPUT)"

telemetry-analysis:
	"$(VENV_PYTHON)" -m pip install -r requirements-evaluation.txt
	"$(VENV_PYTHON)" -m session_risk.analysis.history --input "$(TRAIN_INPUT)" --telemetry --output reports/telemetry

string-ablation:
	"$(VENV_PYTHON)" -m pip install -r requirements-evaluation.txt
	"$(VENV_PYTHON)" -m session_risk.analysis.strings --input "$(TRAIN_INPUT)"
