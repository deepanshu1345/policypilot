.PHONY: install up down migrate dev test lint fmt ingest eval demo models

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
	uv run uvicorn policypilot.api.main:app --reload

ingest:
	uv run python -m policypilot.ingest.cli data/docs --acl data/config/acl.yaml

eval:
	uv run python scripts/eval.py

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff format . && uv run ruff check --fix .

demo: up migrate ingest eval
