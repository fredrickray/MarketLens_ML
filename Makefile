.PHONY: install data train evaluate test run

install:
	pip install -r requirements.txt

data:
	python scripts/build_dataset.py --source auto

train:
	python scripts/train.py --rebuild-data

evaluate:
	python scripts/evaluate.py

test:
	pytest -q

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
