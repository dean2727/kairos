.PHONY: api web reset-tape show-tape digest deploy-api deploy-web deploy-all run-digest-prod

# PYTHONPATH mirrors api/.envrc. Needed for `uv run python scripts/...` because
# those put scripts/ on sys.path[0], and the editable .pth is often UF_HIDDEN
# (Python's site.py skips it). `cd api && cmd` one-liners also race direnv —
# it only exports on the next prompt.

# Loopback by default. The desk robot needs the Mac on the LAN: API_HOST=0.0.0.0 make api
API_HOST ?= 127.0.0.1

api:
	cd api && PYTHONPATH=$$PWD LOG_LEVEL=DEBUG LOG_FILE=logs/kairos.log \
		uv run uvicorn kairos.service.app:app --reload --reload-dir kairos --host $(API_HOST) --port 8000

web:
	set -a && . ./.env && set +a && cd src && bun dev

reset-tape:
	cd api && PYTHONPATH=$$PWD uv run python scripts/reset_tape.py --yes

show-tape:
	cd api && PYTHONPATH=$$PWD uv run python scripts/show_tape.py

digest:
	cd api && PYTHONPATH=$$PWD uv run python scripts/run_digest.py

# Railway deploys upload the working tree (not git HEAD), so commit first if you
# want the deployed image to match a revision. api/ carries alembic upgrade head
# as a pre-deploy step; web/ bakes NEXT_PUBLIC_API_URL at build time.

deploy-api:
	railway up ./api --path-as-root --service api --ci -m "$(m)"

deploy-web:
	railway up ./src --path-as-root --service web --ci -m "$(m)"

deploy-all: deploy-api deploy-web

# One-shot job: redeploying the digest service is how you invoke it.
run-digest-prod:
	railway up ./api --path-as-root --service digest --ci -m "$(m)"
