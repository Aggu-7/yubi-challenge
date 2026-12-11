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
