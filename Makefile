.PHONY: install train train-fast report test lint api app docker

install:
	pip install -e ".[api,app,dev]"

train:        ## tune and compare all models (~5 min)
	python -m student_ml train

train-fast:   ## quick training for CI
	python -m student_ml train --fast

report:       ## figures + analysis in reports/
	python -m student_ml report

test:
	pytest -q

lint:
	ruff check .

api:
	uvicorn api.main:app --reload

app:
	streamlit run app/streamlit_app.py

docker:
	docker build -t student-ml-api . && docker run -p 8000:8000 student-ml-api
