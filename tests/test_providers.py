import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from voiceaudit.providers import LLMRequest, ProviderError, RateLimitError, get_provider
from voiceaudit.providers.ollama import OllamaProvider


class _Handler(BaseHTTPRequestHandler):
    status = 200
    body: dict = {}
    seen: list = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers["Content-Length"])
        type(self).seen.append((self.path, json.loads(self.rfile.read(length))))
        self.send_response(type(self).status)
        if type(self).status == 429:
            self.send_header("Retry-After", "7")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(type(self).body).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.seen = []
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield _Handler, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


REQ = LLMRequest(system="sys", user="usr", seed=7)


def test_ollama_request_and_response(server):
    handler, url = server
    handler.status, handler.body = 200, {"message": {"content": '{"verdicts": []}'},
                                         "prompt_eval_count": 120, "eval_count": 30}
    resp = OllamaProvider(host=url).complete(REQ)
    assert resp.text == '{"verdicts": []}' and resp.prompt_tokens == 120 and resp.completion_tokens == 30
    path, payload = handler.seen[0]
    assert path == "/api/chat" and payload["model"] == "llama3.1:8b"
    assert payload["format"] == "json" and payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0 and payload["options"]["seed"] == 7
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]


def test_ollama_model_missing_hint(server):
    handler, url = server
    handler.status, handler.body = 404, {"error": "model 'llama3.1:8b' not found"}
    with pytest.raises(ProviderError, match="ollama pull") as e:
        OllamaProvider(host=url).complete(REQ)
    assert not e.value.retryable


def test_ollama_rate_limit_and_server_error(server):
    handler, url = server
    handler.status, handler.body = 429, {"error": "slow down"}
    with pytest.raises(RateLimitError) as e:
        OllamaProvider(host=url).complete(REQ)
    assert e.value.retry_after_s == 7
    handler.status = 503
    with pytest.raises(ProviderError) as e:
        OllamaProvider(host=url).complete(REQ)
    assert e.value.retryable


def test_ollama_unreachable_is_retryable_error():
    with pytest.raises(ProviderError) as e:
        OllamaProvider(host="http://127.0.0.1:9", timeout_s=2).complete(REQ)
    assert e.value.retryable


def test_ollama_bad_shape(server):
    handler, url = server
    handler.status, handler.body = 200, {"unexpected": True}
    with pytest.raises(ProviderError, match="shape"):
        OllamaProvider(host=url).complete(REQ)


def test_registry():
    assert get_provider().name == "fake"
    assert get_provider("ollama").model == "llama3.1:8b"
    with pytest.raises(ValueError):
        get_provider("nope")


def _ollama_up() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1) as r:
            return "llama3.1:8b" in r.read().decode()
    except Exception:
        return False


@pytest.mark.skipif(not _ollama_up(), reason="Ollama with llama3.1:8b not running locally")
def test_live_ollama_judges_a_sample(policy, calls):
    from voiceaudit.layers.llm_judge import LLMJudge

    judge = LLMJudge(get_provider("ollama"), policy)
    call = next(c for c in calls if c.call_id == "S11")
    result = judge.judge_group(call, "vulnerable", policy.judge_group_rules()["vulnerable"])
    assert len(result.items) == 4  # decided or escalated, never missing
