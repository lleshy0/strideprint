.PHONY: format-check
format-check:
	@echo "Checking formatting with Ruff"
	ruff format --check . --line-length 120

.PHONY: format
format:
	@echo "Formatting with Ruff"
	ruff check --select I --fix --line-length 120
	ruff format . --line-length 120

.PHONY: test
test:
	@echo "Running tests with coverage"
	coverage run -m pytest -v -p no:warnings tests/unit && coverage report --rcfile=.coveragerc

.PHONY: integration-test
integration-test: build
	@echo "Running integration tests against a fresh stack"
	rm -rf $(CURDIR)/.integration-gallery && mkdir $(CURDIR)/.integration-gallery
	GALLERY_DIR=$(CURDIR)/.integration-gallery docker compose -f infra/docker-compose.yaml up -d
	pytest -v tests/integration; status=$$?; docker compose -f infra/docker-compose.yaml down; exit $$status

.PHONY: build
build:
	@echo "Building the Docker Image"
	docker build . -t strideprint -f infra/build/Dockerfile

.PHONY: seed
seed:
	@echo "Seeding the gallery with the WISDM subjects"
	docker run --rm -v $(CURDIR)/data:/strideprint/data strideprint python scripts/seed_gallery.py

.PHONY: train
train:
	@echo "Triggering the training DAG"
	docker compose -f infra/docker-compose.yaml exec airflow airflow dags trigger strideprint_training

.PHONY: up
up: build
	@echo "Starting all services"
	docker compose -f infra/docker-compose.yaml up -d
	@echo "API docs:   http://localhost:8000/docs"
	@echo "MLflow:     http://localhost:8080"
	@echo "Airflow:    http://localhost:4242"
	@echo "Prometheus: http://localhost:9090"
	@echo "Grafana:    http://localhost:3000"
	@echo "Mailpit:    http://localhost:8025"

.PHONY: down
down:
	@echo "Stopping all services"
	docker compose -f infra/docker-compose.yaml down

PROBES_DIR ?= data/phyphox


.PHONY: request-identify
# for a grafana demo; sends out multiple probes for identification
request-identify:
	@for probe in $$(find $(PROBES_DIR) -type d -name "probe_*" | sort); do \
		printf "%s: " $$probe; \
		curl -s -F accelerometer=@$$probe/Accelerometer.csv -F gyroscope=@$$probe/Gyroscope.csv http://localhost:8000/identify; \
		echo; \
		sleep 1; \
	done