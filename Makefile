.PHONY: install up down migrate dev test lint fmt ingest eval demo models

API_BASE_URL ?= http://127.0.0.1:8011

install:
	uv sync

models:          ## download the real embedding and reranker models (~500 MB)
	uv sync --extra models

up:
	docker compose up -d db

down:
	docker compose down

migrate:
	uv run alembic upgrade head

dev:
	uv run uvicorn policypilot.api.main:app --reload --port 8011

ingest:
	uv run python scripts/ingest.py

eval:
	uv run python scripts/eval.py --base-url $(API_BASE_URL)

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff format . && uv run ruff check --fix .

demo: up migrate ingest eval
