# One command: `make run` builds the image and runs the full pipeline offline (fake provider).
IMAGE ?= voiceaudit
OUT   ?= $(CURDIR)/out

.PHONY: run build test test-docker local eval bench redis-run clean

run: build                     ## build + run end to end on sample data (< 3 min, no keys, no internet at runtime)
	docker run --rm -v "$(OUT):/app/out" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test-docker: build             ## full test suite inside the image
	docker run --rm $(IMAGE) python -m pytest -q

local:                         ## same run without Docker (needs .venv from requirements.lock)
	python -m voiceaudit run

test:
	python -m pytest -q

eval:                          ## metrics table on the held-out test split
	python -m voiceaudit.eval data/synthetic/test --out out/metrics_test.json

bench:                         ## filler-filter token benchmark
	python -m voiceaudit.preprocess.filler_bench data/samples data/synthetic/tune data/synthetic/test

redis-run: build               ## same pipeline through a real Redis Streams queue
	docker network create voiceaudit-net 2>/dev/null || true
	docker run -d --rm --name voiceaudit-redis --network voiceaudit-net redis:7.4.1-alpine
	docker run --rm --network voiceaudit-net -e REDIS_URL=redis://voiceaudit-redis:6379/0 \
		-v "$(OUT):/app/out" $(IMAGE) python -m voiceaudit run --backend redis --out /app/out ; \
	status=$$?; docker stop voiceaudit-redis >/dev/null; exit $$status

clean:
	rm -rf out
