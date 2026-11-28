# Dev shortcuts. `make check` runs exactly what CI runs: lint + tests.
.PHONY: check lint test fmt db-seed db-smoke

check: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest -q

# Auto-fix lint issues and reformat.
fmt:
	uv run ruff check --fix .
	uv run ruff format .

# Live Supabase (reads .env). db-seed DROPS and recreates the emi schema.
db-seed:
	uv run python -m db.seed

db-smoke:
	uv run python -m db.smoke
