.PHONY: install requirements train-ml train-bert promote evaluate test lint serve docker

install:        ## install everything (incl. torch / transformers)
	uv sync --extra dl

requirements:   ## regenerate the pip requirements files from uv.lock
	uv export --no-hashes --no-annotate --no-dev -o requirements.txt -q
	uv export --no-hashes --no-annotate --no-dev --extra dl -o requirements-dl.txt -q
	uv export --no-hashes --no-annotate -o requirements-dev.txt -q

train-ml:       ## train + evaluate the TF-IDF / logistic regression model
	uv run python -m so_tagger.train ml

train-bert:     ## fine-tune + evaluate the BERT model (GPU / Apple MPS if available)
	uv run python -m so_tagger.train bert

promote:        ## promote a candidate version: make promote TYPE=tfidf_logreg VERSION=<id>
	uv run python -m so_tagger.promote $(TYPE) $(VERSION)

evaluate:       ## re-evaluate saved models from disk
	uv run python -m so_tagger.evaluate models/franklin_kalfadang_tfidf_logreg models/franklin_kalfadang_bert

test:
	uv run pytest

lint:
	uv run ruff check src tests scripts && uv run ruff format --check src tests scripts

serve:          ## start the API on http://localhost:8000/docs
	uv run uvicorn so_tagger.api:app --reload --port 8000

docker:
	docker build -t so-tagger . && docker run --rm -p 8000:8000 so-tagger
