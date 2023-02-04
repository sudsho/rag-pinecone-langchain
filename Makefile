.PHONY: install ingest api ui test clean

install:
	pip install -r requirements.txt

ingest:
	python -m src.ingest --pdf data/sample.pdf

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run streamlit_app.py

test:
	pytest -q

clean:
	rm -rf __pycache__ .pytest_cache
	find . -name "*.pyc" -delete
