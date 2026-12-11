import re

import pytest
import yaml

from voiceaudit.models import Checker, Severity
from voiceaudit.policy import DEFAULT_RULES_PATH, Policy


def test_loads_all_45_rules(policy):
    assert len(policy.rules) == 45
    assert policy.rule_ids == {f"COL-{n:02d}" for n in range(1, 46)}


def test_rule_file_matches_policy_document(policy, policy_markdown):
    doc_rules = dict(re.findall(r"^### (COL-\d{2}) — .+?\n\*\*Severity:\*\* (\w+)", policy_markdown, re.M))
    assert set(doc_rules) == policy.rule_ids
    for rule in policy.rules:
        assert rule.severity.value == doc_rules[rule.id].lower(), rule.id


@pytest.mark.parametrize(
    "dpd,stage",
    [(0, None), (1, 0), (30, 0), (31, 1), (60, 1), (61, 2), (90, 2), (91, 3), (5000, 3)],
)
def test_stage_boundaries(policy, dpd, stage):
    assert policy.stage_for_dpd(dpd) == stage


def test_code_rules_need_no_llm(policy):
    code_rules = {r.id for r in policy.rules if r.checker is Checker.CODE}
    assert code_rules == {"COL-01", "COL-02", "COL-03", "COL-41"}


def test_critical_set(policy):
    assert "COL-14" in policy.critical_rule_ids
    assert "COL-06" not in policy.critical_rule_ids
    assert all(policy.rule(r).severity is Severity.CRITICAL for r in policy.critical_rule_ids)


def test_needs_reference_real_metadata_fields(policy):
    from voiceaudit.models import CallMetadata

    fields = set(CallMetadata.model_fields)
    for rule in policy.rules:
        assert set(rule.needs) <= fields, (rule.id, set(rule.needs) - fields)


def _raw():
    return yaml.safe_load(DEFAULT_RULES_PATH.read_text(encoding="utf-8"))


def test_duplicate_rule_ids_rejected():
    raw = _raw()
    raw["rules"].append(dict(raw["rules"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        Policy.model_validate(raw)


def test_stage_gap_rejected():
    raw = _raw()
    raw["stages"][1] = [32, 60]
    with pytest.raises(ValueError, match="stage 1"):
        Policy.model_validate(raw)


def test_unknown_severity_rejected():
    raw = _raw()
    raw["rules"][0]["severity"] = "catastrophic"
    with pytest.raises(ValueError):
        Policy.model_validate(raw)
