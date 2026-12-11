"""SUBMISSION.md follows the assignment template and its 800-word limit."""

import re

from voiceaudit.policy import REPO_ROOT

TEXT = (REPO_ROOT / "SUBMISSION.md").read_text(encoding="utf-8")


def test_submission_word_limit():
    assert len(TEXT.split()) <= 800  # whitespace split counts table pipes too: stricter than needed


def test_submission_has_the_eight_sections_in_order():
    heads = re.findall(r"^## (\d)\. ", TEXT, re.M)
    assert heads == [str(i) for i in range(1, 9)]
    for field in ("Submission Header", "Candidate Name", "Institution & Roll Identifier",
                  "GitHub Repository Link", "Target Commit Hash"):
        assert f"**{field}:**" in TEXT
