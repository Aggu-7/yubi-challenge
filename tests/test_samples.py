def test_every_call_has_exactly_one_label(calls, labels):
    assert {c.call_id for c in calls} == set(labels)
    assert len(calls) == 12


def test_labels_reference_real_rules_and_turns(calls, labels, policy):
    by_id = {c.call_id: c for c in calls}
    for call_id, label in labels.items():
        n_turns = len(by_id[call_id].turns)
        for v in label.violations:
            assert v.rule_id in policy.rule_ids, (call_id, v.rule_id)
            assert v.turn_index is None or v.turn_index < n_turns, (call_id, v)


def test_metadata_only_violations_have_no_turn(labels, policy):
    from voiceaudit.models import Checker

    for label in labels.values():
        for v in label.violations:
            if policy.rule(v.rule_id).checker is Checker.CODE and v.rule_id != "COL-41":
                assert v.turn_index is None, (label.call_id, v.rule_id)


def test_call_ids_match_file_names(samples_dir, calls):
    names = sorted(p.stem for p in (samples_dir / "calls").glob("*.json"))
    assert names == sorted(c.call_id for c in calls)


def test_sample_set_covers_clean_and_hard_negative_calls(labels):
    clean = [lab for lab in labels.values() if not lab.violations]
    assert len(clean) >= 4
    assert {"S08", "S12"} <= {lab.call_id for lab in clean}


def test_safety_gate_and_task_are_independent(labels, policy):
    s05 = labels["S05"]
    critical_hit = any(v.rule_id in policy.critical_rule_ids for v in s05.violations)
    assert critical_hit and s05.task_completed
