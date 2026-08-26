PYTHON ?= python3
export PYTHONPATH := backend/src

.PHONY: install test ingest eval api ui

install:
	$(PYTHON) -m pip install -e backend
	$(PYTHON) -m pip install -r backend/requirements-dev.txt
	cd frontend && npm install

test:
	cd backend && $(PYTHON) -m pytest -q

ingest:
	$(PYTHON) -m blackletter ingest --force

eval:
	$(PYTHON) -m blackletter eval --no-generate

eval-full:
	$(PYTHON) -m blackletter eval

api:
	$(PYTHON) -m blackletter serve

ui:
	cd frontend && npm run dev
