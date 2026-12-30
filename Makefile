.PHONY: setup lint test data train experiment report all quick serve dashboard chat demo docker-build docker-up clean
PY ?= python

setup:            ## install dependencies + the package (editable)
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

lint:
	ruff check src tests

test:
	$(PY) -m pytest -q

data:
	$(PY) -m greencloudops.cli data

train:
	$(PY) -m greencloudops.cli train

experiment:       ## baselines + ablation + stats + matched-SLA sweep
	$(PY) -m greencloudops.cli experiment

report:
	$(PY) -m greencloudops.cli report

all:              ## data -> train -> experiment -> sweep -> figures -> results/report.md
	$(PY) -m greencloudops.cli all

quick:            ## ~5 s smoke run (what CI executes)
	$(PY) -m greencloudops.cli all --quick

chat:             ## talk to the administrator assistant in the terminal
	$(PY) -m greencloudops.cli chat

demo:
	$(PY) -m greencloudops.cli demo --dice

serve:            ## API on :8000 (docs at /docs)
	$(PY) -m greencloudops.cli serve

dashboard:        ## Streamlit on :8501
	streamlit run dashboard/app.py

docker-build:
	docker build -t greencloudops:latest -f docker/Dockerfile .

docker-up:
	docker compose -f docker/docker-compose.yml up --build

clean:
	rm -rf results/* models/*.joblib models/*.json data/raw/*.csv .pytest_cache .ruff_cache
