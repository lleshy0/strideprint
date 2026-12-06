.PHONY: test
test:
	@echo "️🧪 Running Tests with coverage"
	coverage run -m pytest -v -p no:warnings . && coverage report --rcfile=.coveragerc