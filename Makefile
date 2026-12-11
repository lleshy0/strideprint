.PHONY: test
test:
	@echo "Running tests with coverage"
	coverage run -m pytest -v -p no:warnings . && coverage report --rcfile=.coveragerc

.PHONY: format
format:
	@echo "Formatting with Ruff"
	ruff format . --line-length 120

.PHONY: format-check
format-check:
	@echo "Checking Formatting with Ruff"
	ruff check . --line-length 120