import json
import os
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


# opt-in: on CPU this takes minutes, and the standard suite must not depend on a local model
@pytest.mark.skipif(os.environ.get("VOICEAUDIT_LIVE") != "1" or not _ollama_up(),
                    reason="live test: set VOICEAUDIT_LIVE=1 with Ollama + llama3.1:8b running")
def test_live_ollama_judges_a_sample(policy, calls):
    from voiceaudit.layers.llm_judge import LLMJudge

    judge = LLMJudge(get_provider("ollama"), policy)
    call = next(c for c in calls if c.call_id == "S11")
    result = judge.judge_group(call, "vulnerable", policy.judge_group_rules()["vulnerable"])
    assert len(result.items) == 4  # decided or escalated, never missing


# --- groq / gemini against a local mock server ---------------------------------------

from voiceaudit.providers.gemini import GeminiProvider  # noqa: E402
from voiceaudit.providers.groq import GroqProvider  # noqa: E402


class _HeaderHandler(_Handler):
    headers_seen: list = []

    def do_POST(self):  # noqa: N802
        type(self).headers_seen.append(dict(self.headers))
        super().do_POST()


@pytest.fixture
def hserver():
    _HeaderHandler.seen, _HeaderHandler.headers_seen = [], []
    httpd = HTTPServer(("127.0.0.1", 0), _HeaderHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield _HeaderHandler, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_groq_request_shape_and_auth(hserver):
    h, url = hserver
    h.status, h.body = 200, {"choices": [{"message": {"content": '{"verdicts": []}'}}],
                             "usage": {"prompt_tokens": 900, "completion_tokens": 80}}
    resp = GroqProvider(model="openai/gpt-oss-120b", api_key="test-key", url=f"{url}/v1/chat").complete(REQ)
    assert resp.prompt_tokens == 900 and resp.total_tokens == 980
    path, payload = h.seen[0]
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["response_format"] == {"type": "json_object"} and payload["seed"] == 7
    assert h.headers_seen[0]["Authorization"] == "Bearer test-key"
    assert "test-key" not in path


def test_gemini_request_shape_key_in_header_not_url(hserver):
    h, url = hserver
    h.status, h.body = 200, {"candidates": [{"content": {"parts": [{"text": '{"verdicts": []}'}]}}],
                             "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 40}}
    resp = GeminiProvider(api_key="g-key", root=url).complete(REQ)
    assert resp.text == '{"verdicts": []}' and resp.completion_tokens == 40
    path, payload = h.seen[0]
    assert path == "/gemini-3.5-flash:generateContent" and "g-key" not in path
    assert h.headers_seen[0]["X-Goog-Api-Key"] == "g-key"
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert payload["systemInstruction"]["parts"][0]["text"] == "sys"


def test_missing_keys_fail_cleanly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GROQ_API_KEY"):
        GroqProvider(api_key="").complete(REQ)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        GeminiProvider(api_key="").complete(REQ)


def test_groq_429_maps_to_rate_limit(hserver):
    h, url = hserver
    h.status, h.body = 429, {"error": "rate limit"}
    with pytest.raises(RateLimitError):
        GroqProvider(api_key="k", url=url).complete(REQ)


def test_load_env_does_not_override(tmp_path, monkeypatch):
    from voiceaudit.config import load_env

    env = tmp_path / ".env"
    env.write_text('# comment\nVA_TEST_A="from-file"\nexport VA_TEST_B=b\n', encoding="utf-8")
    monkeypatch.setenv("VA_TEST_A", "already-set")
    monkeypatch.delenv("VA_TEST_B", raising=False)
    load_env(env)
    import os

    assert os.environ["VA_TEST_A"] == "already-set" and os.environ["VA_TEST_B"] == "b"
    monkeypatch.delenv("VA_TEST_B")


def test_groq_gives_reasoning_models_headroom(monkeypatch):
    """gpt-oss reasoning tokens count against max_completion_tokens; without headroom the JSON is empty."""
    import voiceaudit.providers.groq as groq_mod

    sent = {}

    def fake_post(url, payload, headers=None, timeout_s=120.0):
        sent.update(payload)
        return {"choices": [{"message": {"content": "{}"}}], "usage": {}}, 1.0

    monkeypatch.setattr(groq_mod, "post_json", fake_post)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    req = LLMRequest(system="s", user="u", max_tokens=500)
    groq_mod.GroqProvider(model="openai/gpt-oss-20b").complete(req)
    assert sent["reasoning_effort"] == "low" and sent["max_completion_tokens"] == 500 + groq_mod.REASONING_HEADROOM_TOKENS
    sent.clear()
    groq_mod.GroqProvider(model="some-other-model").complete(req)
    assert "reasoning_effort" not in sent and sent["max_completion_tokens"] == 500


def test_ollama_gpu_share_from_api_ps():
    from voiceaudit.providers.ollama import gpu_share

    models = [{"name": "llama3.1:8b", "size": 6_000, "size_vram": 0},
              {"name": "other:1b", "size": 1_000, "size_vram": 1_000}]
    assert gpu_share(models, "llama3.1:8b") == 0.0
    assert gpu_share(models, "other:1b") == 1.0
    assert gpu_share(models, "missing") is None
    assert gpu_share([{"name": "x", "size": 0}], "x") is None


def test_groq_reasoning_budget_is_overridable_and_counted():
    g = GroqProvider("openai/gpt-oss-120b", api_key="k")
    assert g.extra_completion_tokens(LLMRequest(system="s", user="u")) == 2048
    assert g.extra_completion_tokens(LLMRequest(system="s", user="u", reasoning_tokens=700)) == 700
    assert GroqProvider("llama-3.3-70b-versatile", api_key="k").extra_completion_tokens(
        LLMRequest(system="s", user="u")) == 0


def test_groq_request_too_large_429_is_not_retried(hserver):
    h, url = hserver
    h.status, h.body = 429, {"error": {"message": "Request too large for model on tokens per minute (TPM): "
                                                  "Limit 8000, Requested 9100"}}
    with pytest.raises(ProviderError) as e:
        GroqProvider(api_key="k", url=url).complete(REQ)
    assert not isinstance(e.value, RateLimitError) and not e.value.retryable


def test_groq_daily_quota_429_fails_fast_with_retry_hint(hserver):
    from voiceaudit.providers.base import DailyLimitError

    h, url = hserver
    h.status, h.body = 429, {"error": {"message": "Rate limit reached on tokens per day (TPD): Limit 200000, "
                                                  "Used 199848, Requested 2637. Please try again in 17m53.5s."}}
    with pytest.raises(DailyLimitError) as e:
        GroqProvider(api_key="k", url=url).complete(REQ)
    assert not e.value.retryable and e.value.retry_in_s == pytest.approx(17 * 60 + 53.5)
