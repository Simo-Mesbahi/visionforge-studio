.PHONY: setup models test lint web browser benchmark serve api docker
setup:
	python -m pip install -r requirements-dev.txt
	python -m pip install -e . --no-deps
	npm ci --ignore-scripts
models:
	python -m visionforge.cli models fetch --all
test:
	VF_TEST_REAL=1 python -m pytest
	npm test
lint:
	ruff check src tests scripts
	ruff format --check src tests scripts
web:
	npm run build
browser:
	python scripts/smoke_browser.py
benchmark:
	python -m visionforge.cli benchmark web/samples/chelsea.jpg web/samples/coffee.jpg web/samples/astronaut.jpg --output reports/benchmark.json
serve:
	python -m http.server 8080 --bind 127.0.0.1 --directory dist
api:
	python -m uvicorn visionforge.api:app --host 127.0.0.1 --port 8000
docker:
	docker compose up --build -d
