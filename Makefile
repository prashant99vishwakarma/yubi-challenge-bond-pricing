PYTHON ?= python

.PHONY: run test benchmark docker-build docker-run

run:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

benchmark:
	$(PYTHON) -m src.cli run --bench-bonds 50000

docker-build:
	docker build -t yubi-bond-pricing:latest .

docker-run: docker-build
	docker run --rm yubi-bond-pricing:latest
