# Works with Docker or Podman.
CONTAINER ?= $(shell command -v docker || command -v podman)
PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
DB_CONTAINER ?= cqa-db
DB_IMAGE ?= pgvector/pgvector:pg17
DB_VOLUME ?= cqa-pgdata
MODEL_CACHE_DIR ?= data/models

.PHONY: install db-up db-down ingest test test-all lint eval serve

install: ## create the virtualenv and install the package with dev tools
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -e ".[dev]"

db-up: ## start Postgres + pgvector on localhost:5433 (idempotent)
	@if $(CONTAINER) container inspect $(DB_CONTAINER) >/dev/null 2>&1; then \
		$(CONTAINER) start $(DB_CONTAINER) >/dev/null; \
	else \
		$(CONTAINER) run -d --name $(DB_CONTAINER) \
			-e POSTGRES_USER=cqa -e POSTGRES_PASSWORD=cqa -e POSTGRES_DB=cqa \
			-p 5433:5432 -v $(DB_VOLUME):/var/lib/postgresql/data $(DB_IMAGE) >/dev/null; \
	fi
	@until $(CONTAINER) exec $(DB_CONTAINER) pg_isready -U cqa -d cqa >/dev/null 2>&1; do sleep 1; done
	@echo "Postgres is ready on localhost:5433"

db-down: ## stop the database container (data stays in the volume)
	-$(CONTAINER) stop $(DB_CONTAINER)

ingest: ## download (if missing), parse, embed and store both regulations
	$(BIN)/cqa ingest

test: ## unit tests (no network, database or models)
	$(BIN)/pytest

test-all: ## every test, including integration (needs db-up) and slow (real models)
	FASTEMBED_CACHE_PATH=$(MODEL_CACHE_DIR) $(BIN)/pytest -m ""

lint: ## ruff checks
	$(BIN)/ruff check .

# Retrieval eval over every mode (multi_query_rerank calls Claude once per question), then
# the answer eval with the judge, using RETRIEVAL_MODE.
eval: ## retrieval and answer evals; results go to evals/results
	$(BIN)/cqa eval retrieval
	$(BIN)/cqa eval answers --judge

serve: ## API + web UI on http://127.0.0.1:8000
	$(BIN)/cqa serve
