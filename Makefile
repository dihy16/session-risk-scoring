INPUT ?= stream_sessions.csv

ifeq ($(OS),Windows_NT)
PYTHON ?= python
VENV_PYTHON := .venv/Scripts/python.exe
else
PYTHON ?= python3.11
VENV_PYTHON := .venv/bin/python
endif

.PHONY: setup test replay

setup:
	"$(PYTHON)" -m venv .venv
	"$(VENV_PYTHON)" -m pip install -r requirements.txt -e .

test:
	"$(VENV_PYTHON)" -m unittest discover -s tests -v

replay:
	"$(VENV_PYTHON)" -m session_risk.replay --input "$(INPUT)"
