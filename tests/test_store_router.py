import pytest
from conftest import make_call

from voiceaudit.config import PipelineConfig, Routing, load_config
from voiceaudit.models import Layer
from voiceaudit.pipeline import Pipeline
from voiceaudit.preprocess.format import TokenCounter
from voiceaudit.router import chunk_turns, needs_chunking, next_layer, start_layer
from voiceaudit.store import Store

R = Routing()


@pytest.mark.parametrize("tokens,layer", [(1, Layer.L1), (700, Layer.L1), (701, Layer.L2),
                                          (1500, Layer.L2), (1501, Layer.L3), (9000, Layer.L3)])
def test_start_layer_cutoffs(tokens, layer):
    assert start_layer(tokens, R) is layer


def test_ladder():
    assert next_layer(Layer.L1) is Layer.L2 and next_layer(Layer.L3) is None
    assert needs_chunking(7001, R) and not needs_chunking(7000, R)


def test_routing_config_validated():
    with pytest.raises(ValueError):
        Routing(l1_max_tokens=2000, l2_max_tokens=1500)


def test_configs_load():
    assert load_config().layers["layer1"].provider == "fake"
    from voiceaudit.policy import REPO_ROOT

    live = load_config(REPO_ROOT / "config" / "live.yaml")
    assert live.layers["layer2"].model == "openai/gpt-oss-20b"
    assert live.rate_limits["groq:openai/gpt-oss-120b"].tpm == 8000


def test_chunks_cover_every_turn_in_order_with_overlap():
    turns = [f"turn {i} " + "word " * 50 for i in range(40)]
    call = make_call(*turns)
    r = Routing(l1_max_tokens=10, l2_max_tokens=20, chunk_above_tokens=500, chunk_tokens=400, chunk_overlap_turns=2)
    chunks = chunk_turns(call, TokenCounter(), r)
    assert len(chunks) > 1
    seen = [t.index for c in chunks for t in c]
    assert sorted(set(seen)) == list(range(40))
    for a, b in zip(chunks, chunks[1:]):
        assert [t.index for t in a][-2:] == [t.index for t in b][:2]  # overlap kept
        assert b[0].index > a[0].index  # always makes progress


def test_short_call_single_chunk():
    call = make_call("Hello.", "Hi.")
    assert chunk_turns(call, TokenCounter(), R) == [call.turns]


# --- store --------------------------------------------------------------------------


@pytest.fixture
def store_and_reports(policy, calls):
    pl = Pipeline(policy, PipelineConfig())
    return Store(), [pl.audit(c) for c in calls]


def _save(store, policy, report):
    store.save(report, {r.id: r.severity for r in policy.rules}, policy.critical_rule_ids)


def test_store_roundtrip(policy, store_and_reports):
    store, reports = store_and_reports
    for r in reports:
        _save(store, policy, r)
    back = store.load_report(reports[3].call_id, reports[3].policy_version)
    assert back.verdicts == reports[3].verdicts
    assert back.review == tuple(sorted(reports[3].review, key=lambda x: x.rule_id))


def test_store_idempotent_on_resave(policy, store_and_reports):
    store, reports = store_and_reports
    for _ in range(3):
        for r in reports:
            _save(store, policy, r)
    assert store.count_calls() == len(reports)
    n_rows = store.conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
    assert n_rows == sum(len(r.verdicts) for r in reports)
    open_items = store.review_queue()
    assert len(open_items) == sum(len(r.review) for r in reports)


def test_reaudit_clears_stale_review_items(policy, store_and_reports):
    store, reports = store_and_reports
    flagged = next(r for r in reports if r.review)
    _save(store, policy, flagged)
    _save(store, policy, flagged.model_copy(update={"review": ()}))
    assert store.review_queue() == []


def test_violations_per_1k_and_review_order(policy, store_and_reports):
    store, reports = store_and_reports
    for r in reports:
        _save(store, policy, r)
    per = store.violations_per_1k()
    assert per["COL-01"]["count"] == 1 and per["COL-01"]["per_1k"] == pytest.approx(1000 / 12)
    queue = store.review_queue()
    severities = [q["severity"] for q in queue]
    assert severities == sorted(severities, key=["critical", "major", "minor"].index)


def test_policy_version_is_part_of_key(policy, store_and_reports):
    store, reports = store_and_reports
    _save(store, policy, reports[0])
    _save(store, policy, reports[0].model_copy(update={"policy_version": "2.0"}))
    assert store.count_calls() == 2 and store.count_calls("2.0") == 1
