.PHONY: api web reset-tape show-tape digest

# PYTHONPATH mirrors api/.envrc. Needed for `uv run python scripts/...` because
# those put scripts/ on sys.path[0], and the editable .pth is often UF_HIDDEN
# (Python's site.py skips it). `cd api && cmd` one-liners also race direnv —
# it only exports on the next prompt.

api:
	cd api && PYTHONPATH=$$PWD KAIROS_LOG_LEVEL=DEBUG KAIROS_LOG_FILE=logs/kairos.log \
		uv run uvicorn kairos.service.app:app --reload --reload-dir kairos --port 8000

web:
	cd src && bun dev

reset-tape:
	cd api && PYTHONPATH=$$PWD uv run python scripts/reset_tape.py --yes

show-tape:
	cd api && PYTHONPATH=$$PWD uv run python scripts/show_tape.py

digest:
	cd api && PYTHONPATH=$$PWD uv run python scripts/run_digest.py
