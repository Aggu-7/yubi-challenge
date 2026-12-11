# Voice-agent policy auditor. Build: docker build -t voiceaudit .   Run: docker run --rm voiceaudit
# Offline at runtime: default config uses the fake provider; the tokenizer is fetched at build time.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PYTHONPATH=/app/src

WORKDIR /app

# exact pins; nothing resolved at build time beyond requirements.lock
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

# o200k_base tokenizer (gpt-oss proxy) cached into the image so runs need no network.
# If this download fails the code falls back to 1.6 tokens/word, so the build does not fail on it.
RUN python -c "import tiktoken; tiktoken.get_encoding('o200k_base')" || echo "tokenizer prefetch failed; word fallback will be used"

# run from source (PYTHONPATH): no package build step, so no build backend to download
COPY pyproject.toml README.md SUBMISSION.md ./
COPY src ./src

COPY policy ./policy
COPY config ./config
COPY data ./data
COPY tests ./tests

RUN useradd --create-home auditor && mkdir -p /app/out && chown -R auditor /app
USER auditor

CMD ["python", "-m", "voiceaudit", "run", "--out", "/app/out"]
