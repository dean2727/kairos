.PHONY: api web

api:
	cd api && uv run uvicorn kairos.service.app:app --reload --reload-dir kairos --port 8000

web:
	cd src && bun dev
