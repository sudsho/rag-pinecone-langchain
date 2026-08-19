.PHONY: install smoke ingest api ui test clean docker-build docker-up docker-down

install:
	pip install -r requirements.txt

# offline end-to-end demo: no API keys, no network, no model download.
# hashing embedder + in-memory vector store + extractive LLM.
smoke:
	python scripts/smoke.py

ingest:
	python -m src.ingest --pdf data/sample.pdf

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run streamlit_app.py

test:
	pytest -q

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf __pycache__ .pytest_cache
	find . -name "*.pyc" -delete
