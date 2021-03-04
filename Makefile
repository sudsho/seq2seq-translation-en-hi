.PHONY: install train eval test serve clean

install:
	pip install -r requirements.txt

train:
	python -m src.train --config configs/default.yaml

eval:
	python -m src.bleu --config configs/default.yaml

test:
	pytest tests/ -v

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
