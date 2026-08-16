.DEFAULT_GOAL := help
.PHONY: help install install-ml lint format test test-cov ci build search validate monitor \
        check-index api ui docker clean

# Offline profile: no model download, no database. Everything under `make ci`
# runs with these, which is what keeps the test stage fast enough to gate on.
OFFLINE := SEARCH_DATA_SOURCE=csv SEARCH_TEXT_BACKEND=simple SEARCH_EMBEDDING_BACKEND=hashing

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with dev tooling and the API (no ML stack)
	pip install -e '.[dev,api,app]'

install-ml:  ## Install everything, including the ML stack and spaCy model
	pip install -e '.[ml,api,app,mongo,dev]'
	python -m spacy download en_core_web_sm

lint:  ## Lint and type-check
	ruff check src tests
	ruff format --check src tests
	mypy

format:  ## Auto-fix formatting and lint issues
	ruff check --fix src tests
	ruff format src tests

test:  ## Run the test suite
	pytest

test-cov:  ## Run tests with a coverage report
	pytest --cov --cov-report=term-missing --cov-report=html

# Mirrors .github/workflows/ci.yml exactly. If the two drift, the local gate
# stops predicting the remote one and people stop trusting it.
ci: lint test  ## What CI runs: lint, type-check, test, then the full offline pipeline
	$(OFFLINE) sbert-search build --index-backend numpy
	$(OFFLINE) sbert-search check-index
	$(OFFLINE) sbert-search search "credit card fraud detection"
	$(OFFLINE) sbert-search monitor
	$(OFFLINE) sbert-search validate

build:  ## Build the search index (uses .env settings)
	sbert-search build

search:  ## Query the index: make search Q="credit card fraud"
	sbert-search search "$(Q)"

check-index:  ## Verify index/mappings/manifest agree
	sbert-search check-index

validate:  ## Deploy gate: exit 3 means do not deploy
	sbert-search validate

monitor:  ## Data drift check: exit 2 means upstream data changed
	sbert-search monitor

api:  ## Run the FastAPI service on :8000
	sbert-search serve --reload

ui:  ## Run the Streamlit front end (needs `make api` in another shell)
	streamlit run src/sbert_search/app/streamlit_app.py

docker:  ## Build the index and serve API + UI in containers
	docker compose up --build

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml reports build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
