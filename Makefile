.PHONY: api web

# DEBUG + file logging for voice testing; path is relative to api/.
api:
	cd api && KAIROS_LOG_LEVEL=DEBUG KAIROS_LOG_FILE=logs/kairos.log \
		uv run uvicorn kairos.service.app:app --reload --reload-dir kairos --port 8000

web:
	cd src && bun dev
