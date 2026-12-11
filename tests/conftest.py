from pathlib import Path

import pytest

from voiceaudit.policy import REPO_ROOT, load_calls, load_labels, load_policy

SAMPLES = REPO_ROOT / "data" / "samples"


@pytest.fixture(scope="session")
def policy():
    return load_policy()


@pytest.fixture(scope="session")
def calls():
    return load_calls(SAMPLES / "calls")


@pytest.fixture(scope="session")
def labels():
    return load_labels(SAMPLES / "labels.json")


@pytest.fixture(scope="session")
def policy_markdown() -> str:
    return (REPO_ROOT / "policy" / "collections_policy_v1.md").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    return SAMPLES


def make_call(*turns, **metadata):
    """Build a Call from alternating texts. A turn may be a str (speaker alternates,
    agent first) or a (speaker, text) / (speaker, text, asr_confidence) tuple."""
    from voiceaudit.models import Call

    md = {
        "call_id": "T01", "policy_version": "1.0", "direction": "outbound",
        "call_start": "2027-01-12T11:00:00+05:30", "product": "personal_loan", "dpd": 20,
        "total_outstanding_inr": 100000, "overdue_amount_inr": 10000, "customer_first_name": "Asha",
        "attempts_today": 1, "connected_today": 1,
    }
    md.update(metadata)
    built = []
    for i, t in enumerate(turns):
        if isinstance(t, str):
            t = ("agent" if i % 2 == 0 else "customer", t)
        turn = {"index": i, "speaker": t[0], "text": t[1]}
        if len(t) > 2:
            turn["asr_confidence"] = t[2]
        built.append(turn)
    return Call.model_validate({"metadata": md, "turns": built})
