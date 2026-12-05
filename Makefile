PYTHON := $(shell command -v python3 >/dev/null 2>&1 && echo python3 || echo python)
TASK := PYTHONPATH=src $(PYTHON) -m aegis.tools.tasks

.PHONY: run run-local docker test test-docker test-full lint check bench stress train full report replay dashboard verify verify-docker finalize clean

run:
	$(TASK) run

run-local:
	$(TASK) run-local

docker:
	$(TASK) docker

test:
	$(TASK) test

test-docker:
	$(TASK) test-docker

test-full:
	$(TASK) test-full

lint:
	$(TASK) lint

check:
	$(TASK) check

bench:
	$(TASK) bench

stress:
	$(TASK) stress

train:
	$(TASK) train

full:
	$(TASK) full

report:
	$(TASK) report

replay:
	$(TASK) replay

dashboard:
	$(TASK) dashboard

verify:
	$(TASK) verify

verify-docker:
	$(TASK) verify-docker

finalize:
	$(TASK) finalize

clean:
	$(TASK) clean
