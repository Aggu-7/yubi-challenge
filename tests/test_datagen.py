import json
import re
from collections import Counter

import pytest

from voiceaudit.datagen.__main__ import generate
from voiceaudit.datagen.generator import en_words, hi_words, indian_digits, load_profile
from voiceaudit.models import Call, CallLabel
from voiceaudit.policy import REPO_ROOT, load_calls, load_labels, load_policy
from voiceaudit.preprocess.numbers import rupee_amounts

SYN = REPO_ROOT / "data" / "synthetic"


@pytest.mark.parametrize("n", [7, 99, 100, 512, 18400, 240000, 3450000, 12600])
def test_number_words_round_trip_through_parser(n):
    assert [a.value for a in rupee_amounts(f"rupees {en_words(n)}")] == [n]
    assert [a.value for a in rupee_amounts(f"{hi_words(n)} rupaye")] == [n]


def test_indian_digit_grouping():
    assert indian_digits(3450000) == "34,50,000" and indian_digits(999) == "999"


@pytest.fixture(scope="module")
def small_run():
    return generate("meridian_v1", 60, seed=4242)


def test_generation_is_deterministic():
    a = generate("meridian_v1", 15, seed=7)[1]
    b = generate("meridian_v1", 15, seed=7)[1]
    assert [x.call for x in a] == [x.call for x in b] and [x.label for x in a] == [x.label for x in b]


def test_every_call_and_label_is_valid(small_run):
    _, accepted, _ = small_run
    for b in accepted:
        Call.model_validate(b.call)
        CallLabel.model_validate(b.label)


def test_planted_markers_are_in_the_labelled_turns(small_run):
    _, accepted, _ = small_run
    for b in accepted:
        for pl in b.plants:
            if pl.check == "text":
                assert pl.marker in b.call["turns"][pl.turn]["text"], (b.label["call_id"], pl.kind)


def test_labels_come_from_profile_mapping(small_run):
    profile, accepted, _ = small_run
    for b in accepted:
        expected = {rid for pl in b.plants for rid in profile.violations.get(pl.kind, ())}
        assert {v["rule_id"] for v in b.label["violations"]} == expected


def test_agent_turns_have_no_word_level_asr_noise(small_run):
    _, accepted, _ = small_run
    for b in accepted:
        for t in b.call["turns"]:
            if t["speaker"] == "agent":
                assert not re.search(r"\b(um|uh),", t["text"]), t["text"]


def test_clean_promises_are_confirmed_with_sms(small_run):
    _, accepted, _ = small_run
    ptp = re.compile(r"\b(i'?ll pay|i will pay|pay kar dunga|amount pay kar dunga)\b", re.I)
    for b in accepted:
        if "ptp_not_confirmed" in b.label["tags"]:
            continue
        turns = b.call["turns"]
        for i, t in enumerate(turns):
            if t["speaker"] == "customer" and ptp.search(t["text"]):
                later = [x["text"].lower() for x in turns[i + 1:] if x["speaker"] == "agent"]
                assert any("confirm" in x and "sms" in x for x in later), b.label["call_id"]


def test_committed_dataset_shape():
    report = json.loads((SYN / "generation_report.json").read_text(encoding="utf-8"))
    assert 300 <= report["accepted"] <= 500
    tune, test = load_labels(SYN / "tune" / "labels.json"), load_labels(SYN / "test" / "labels.json")
    assert not set(tune) & set(test)
    labels = list(tune.values()) + list(test.values())
    n = len(labels)
    assert abs(sum(lb.language == "hinglish" for lb in labels) / n - 0.40) < 0.07
    assert abs(sum(not lb.violations for lb in labels) / n - 0.60) < 0.07
    mix = Counter(lb.call_type for lb in labels)
    assert abs(mix["quick_promise_to_pay"] / n - 0.30) < 0.07
    assert any("injection" in t for lb in labels for t in lb.tags)
    assert any("pii_split" in lb.tags for lb in labels)
    assert any("asr_noise" in lb.tags for lb in labels)


def test_committed_calls_match_labels_and_policy():
    for split in ("tune", "test"):
        calls = load_calls(SYN / split / "calls")
        labels = load_labels(SYN / split / "labels.json")
        assert {c.call_id for c in calls} == set(labels)
    policy = load_policy()
    assert all(v.rule_id in policy.rule_ids for lb in labels.values() for v in lb.violations)


def test_second_policy_dataset_uses_its_own_rules():
    policy = load_policy(REPO_ROOT / "policy" / "rules_v2_northwind.yaml")
    labels = load_labels(REPO_ROOT / "data" / "synthetic_v2" / "test" / "labels.json")
    rule_ids = {v.rule_id for lb in labels.values() for v in lb.violations}
    assert rule_ids and rule_ids <= policy.rule_ids
    calls = load_calls(REPO_ROOT / "data" / "synthetic_v2" / "test" / "calls")
    assert all("Northwind" in c.turns[0].text or c.metadata.direction.value == "inbound" for c in calls
               if c.turns[0].speaker.value == "agent")


def test_profiles_reference_existing_rules():
    for name in ("meridian_v1", "northwind_v2"):
        profile = load_profile(name)
        policy = load_policy(profile.policy_path)
        assert {r for rules in profile.violations.values() for r in rules} <= policy.rule_ids


# --- held-out hard critical set ----------------------------------------------------------


def test_hard_mode_uses_only_holdout_phrasings():
    from voiceaudit.datagen.phrases import P
    from voiceaudit.datagen.phrases_holdout import HOLDOUT_KINDS, HOLDOUT_P

    _, accepted, _ = generate("meridian_v1", 30, seed=99, mode="hard_critical")
    holdout = {t for en, hi in HOLDOUT_P.values() for t in en + hi}
    planted = [pl for b in accepted for pl in b.plants]
    assert planted and all(pl.kind in HOLDOUT_KINDS for pl in planted)
    for b in accepted:
        for pl in b.plants:
            assert any(pl.marker.startswith(h.split("{")[0][:20]) for h in holdout), pl.marker
    # the standard bank's phrasings for these keys never appear in hard calls
    standard = {t for k in HOLDOUT_P for en, hi in [P[k]] for t in en + hi}
    texts = {t["text"] for b in accepted for t in b.call["turns"]}
    assert not any(s.split("{")[0] in t for s in standard for t in texts if len(s.split("{")[0]) > 25)


def test_committed_hard_set_can_test_the_gate():
    from voiceaudit.eval.metrics import _zero_miss_n

    report = json.loads((REPO_ROOT / "data/synthetic_hard/generation_report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "hard_critical"
    labels = load_labels(REPO_ROOT / "data/synthetic_hard/test/labels.json")
    crit = load_policy().critical_rule_ids
    n_crit = sum(v.rule_id in crit for lb in labels.values() for v in lb.violations)
    assert n_crit >= _zero_miss_n(0.98)  # enough critical violations to show 98% at all
