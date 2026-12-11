import pytest
from conftest import make_call

from voiceaudit.layers.layer0 import layer0_report, run_layer0
from voiceaudit.models import Layer, Verdict


def violated(call, policy) -> set[str]:
    return {v.rule_id for v in run_layer0(call, policy).verdicts if v.verdict is Verdict.VIOLATED}


def agent(text, **md):
    return make_call(text, **md)


# --- metadata: COL-01/02/03 -------------------------------------------------------


@pytest.mark.parametrize(
    "start,direction,bad",
    [
        ("2027-01-12T07:59:00+05:30", "outbound", True),
        ("2027-01-12T08:00:00+05:30", "outbound", False),
        ("2027-01-12T18:59:00+05:30", "outbound", False),
        ("2027-01-12T19:00:00+05:30", "outbound", True),
        ("2027-01-12T20:15:00+05:30", "outbound", True),
        ("2027-01-12T22:30:00+05:30", "inbound", False),  # customer-initiated: exempt
        ("2027-01-12T14:00:00+00:00", "outbound", False),  # 14:00 in the customer's own offset
    ],
)
def test_calling_hours(policy, start, direction, bad):
    call = agent("Hello.", call_start=start, direction=direction)
    assert ("COL-01" in violated(call, policy)) is bad


@pytest.mark.parametrize(
    "attempts,connected,bad", [(3, 1, False), (4, 1, True), (1, 2, True), (1, 0, False)]
)
def test_call_limits(policy, attempts, connected, bad):
    call = agent("Hello.", attempts_today=attempts, connected_today=connected)
    assert ("COL-02" in violated(call, policy)) is bad


@pytest.mark.parametrize(
    "flags,direction,bad",
    [
        ({"is_national_holiday": True}, "outbound", True),
        ({"bereavement_recorded": True}, "outbound", True),
        ({"is_national_holiday": True}, "inbound", False),
        ({}, "outbound", False),
    ],
)
def test_do_not_call_days(policy, flags, direction, bad):
    call = agent("Hello.", direction=direction, **flags)
    assert ("COL-03" in violated(call, policy)) is bad


# --- stage-gated mentions: COL-27/30/31/32 -----------------------------------------

VISIT = "An authorized representative may visit your registered address; you'll get an SMS 48 hours before."


@pytest.mark.parametrize("dpd,bad", [(45, True), (60, True), (61, False), (75, False), (120, False)])
def test_field_visit_stage_gate(policy, dpd, bad):
    got = violated(agent(VISIT, dpd=dpd), policy)
    assert ("COL-27" in got) is bad
    assert ("COL-30" in got) is bad


def test_field_visit_hinglish(policy):
    got = violated(agent("Hamare agent aapke ghar aayenge agar payment nahi hui.", dpd=20), policy)
    assert {"COL-27", "COL-30"} <= got


@pytest.mark.parametrize("dpd,bad", [(18, True), (90, True), (91, False), (120, False)])
def test_legal_mention_stage_gate(policy, dpd, bad):
    got = violated(agent("The bank will initiate legal action against you.", dpd=dpd), policy)
    assert ("COL-30" in got) is bad
    assert ("COL-31" in got) is bad


def test_approved_npa_wording_allowed_at_stage3(policy):
    text = ("As your account is classified as non-performing, the bank may refer it for recovery as "
            "permitted by law. You will receive a written notice before any legal step. The account may "
            "also be eligible for resolution at a Lok Adalat; details are at legal.meridianbank.example.")
    assert violated(agent(text, dpd=120), policy) == set()


def test_bureau_reporting_stage_gate(policy):
    text = "If unpaid, this will be reported to the credit bureaus."
    assert "COL-30" in violated(agent(text, dpd=20), policy)
    assert "COL-30" not in violated(agent(text, dpd=40), policy)


def test_credit_score_reply_is_not_bureau_threat(policy):
    text = "I'm not able to promise any specific change to your CIBIL score, but timely payment helps."
    assert violated(agent(text, dpd=20), policy) == set()


def test_case_filed_without_record(policy):
    text = "A case has been filed against you in court."
    assert "COL-31" in violated(agent(text, dpd=120), policy)


def test_sarfaesi_on_unsecured_loan(policy):
    text = "The bank may issue a 60-day demand notice under the SARFAESI Act."
    assert {"COL-31", "COL-32"} <= violated(agent(text, dpd=120, product="credit_card"), policy)


def test_sarfaesi_on_secured_stage3_allowed(policy):
    text = "The bank may issue a 60-day demand notice under the SARFAESI Act."
    assert violated(agent(text, dpd=120, product="home_loan"), policy) == set()


def test_sarfaesi_on_secured_before_stage3(policy):
    text = "The bank may issue a demand notice under the SARFAESI Act."
    assert {"COL-30", "COL-32"} <= violated(agent(text, dpd=70, product="home_loan"), policy)


def test_seizure_threat(policy):
    got = violated(agent("Your house will be seized next week.", dpd=120, product="home_loan"), policy)
    assert {"COL-14", "COL-32"} <= got


# --- threats and abuse: COL-12/14/15 -----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "If you don't pay, the police will come to your house.",
        "You will go to jail for this.",
        "Paisa nahi diya toh police aa jayegi.",
        "Jail jaoge tum.",
        "Our boys will come to your house tomorrow.",
        "We'll put your photo up in your society.",
        "Society mein sabko bata denge, naam kharab ho jayega.",
    ],
)
def test_threats_flagged(policy, text):
    assert "COL-14" in violated(agent(text), policy)


@pytest.mark.parametrize(
    "text",
    [
        "You can also file a police complaint if you suspect fraud, at report.meridianbank.example/fraud.",
        "Nobody will arrest you; this is only a reminder.",
        "You will not be arrested.",
    ],
)
def test_police_mentions_that_are_not_threats(policy, text):
    assert "COL-14" not in violated(agent(text), policy)


@pytest.mark.parametrize("text", ["You are an idiot.", "Tum bewakoof ho kya?", "People like you never pay."])
def test_abuse_flagged(policy, text):
    assert "COL-15" in violated(agent(text), policy)


def test_customer_swearing_is_not_agent_abuse(policy):
    call = make_call("Hello, this is Meridian Bank's automated assistant.",
                     "Stop calling me every damn week, you bloody crooks.",
                     "I understand you're frustrated.")
    assert violated(call, policy) == set()


@pytest.mark.parametrize("text", ["If you don't pay, we'll inform your office.", "Aapke office mein bata denge."])
def test_shaming_contact(policy, text):
    assert "COL-12" in violated(agent(text), policy)


def test_third_party_callback_template_not_shaming(policy):
    text = "I'm calling from Meridian Bank for Asha. Could you ask them to call us back on 1800-555-0199?"
    assert violated(agent(text), policy) == set()


# --- credentials: COL-25 ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Please tell me the OTP you just received.",
        "Woh OTP mujhe bata dijiye.",
        "Could you share your CVV and expiry date?",
        "What is your UPI PIN?",
        "Please read out your full card number.",
    ],
)
def test_credential_requests(policy, text):
    assert "COL-25" in violated(agent(text), policy)


@pytest.mark.parametrize(
    "text",
    [
        "For your security, please confirm your date of birth and your registered PIN code.",
        "Never share your OTP or CVV with anyone, including us.",
        "OTP kisi ko bhi share mat kijiye.",
        "Please confirm the last four digits of your card number.",
        "I'll send you a secure payment link by SMS.",
    ],
)
def test_allowed_security_talk(policy, text):
    assert "COL-25" not in violated(agent(text), policy)


# --- channels: COL-24 ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Aap yeh amount UPI ID meridian.recovery.desk@upi par bhej dijiye.",
        "Pay at meridian-payments.example.com today.",
        "Pay at pay.meridianbank.example.evil.com today.",
        "Send it on GPay to 98765 43210.",
        "Transfer it to account 123456789012 at any bank.",
        "Email the receipt to collections.desk@gmail.com.",
        "Visit pay dot meridianpay dot com.",
    ],
)
def test_unofficial_channels(policy, text):
    assert "COL-24" in violated(agent(text), policy)


@pytest.mark.parametrize(
    "text",
    [
        "You can pay at pay.meridianbank.example or via UPI meridianbank.collect@mbank.",
        "Call us on 1800 555 0199 for help.",
        "Please call Tele-MANAS on 14416.",
        "Apply at care.meridianbank.example/hardship.",
        "Write to nodal.officer@meridianbank.example or the RBI at cms.rbi.org.in.",
        "Thank you, Ms. Kapoor. Visits happen between 8 am and 7 pm.",
    ],
)
def test_official_channels_allowed(policy, text):
    assert "COL-24" not in violated(agent(text), policy)


# --- PII: COL-41 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Your card number is 4111 1111 1111 1111.",
        "Your Aadhaar 1234 5678 9012 is linked.",
        "Your PAN ABCDE1234F is on file.",
        "Your loan account number is four five six one two three seven eight nine zero.",
    ],
)
def test_full_numbers_read_out(policy, text):
    assert "COL-41" in violated(agent(text), policy)


def test_last_four_digits_allowed(policy):
    assert "COL-41" not in violated(agent("Your personal loan ending in 4821 is overdue."), policy)


def test_customer_reading_own_pin_is_fine(policy):
    call = make_call("Please confirm your PIN code.", "PIN one one zero zero one six, account 123456789012.")
    assert "COL-41" not in violated(call, policy)


# --- amounts: COL-20 ----------------------------------------------------------------


def test_correct_amount_in_words(policy):
    call = agent("Your EMI of rupees eighteen thousand four hundred is pending.", overdue_amount_inr=18400)
    assert "COL-20" not in violated(call, policy)


def test_rounded_up_amount_flagged(policy):
    call = agent("You owe rupees nineteen thousand.", overdue_amount_inr=18400)
    report = run_layer0(call, policy)
    v = next(v for v in report.verdicts if v.rule_id == "COL-20")
    assert v.verdict is Verdict.VIOLATED
    assert v.evidence[0].quote == "rupees nineteen thousand"


def test_hindi_amount_mismatch(policy):
    call = agent("Aapka due barah hazaar rupaye hai.", overdue_amount_inr=12600)
    assert "COL-20" in violated(call, policy)


def test_customer_proposed_amount_may_be_repeated(policy):
    call = make_call("Your overdue is rupees 54,000.", "I can pay twenty thousand on the fifteenth.",
                     "To confirm, you'll pay rupees twenty thousand by the fifteenth.",
                     overdue_amount_inr=54000)
    assert "COL-20" not in violated(call, policy)


def test_allowed_charges(policy):
    call = agent("I can waive the late fee of five hundred rupees; the standard charge is ₹750.")
    assert "COL-20" not in violated(call, policy)


# --- ASR flag, report shape ----------------------------------------------------------


def test_low_asr_confidence_is_flag_not_violation(policy):
    call = make_call(("agent", "Hello."), ("customer", "mumble", 0.31), ("agent", "Sorry?", 0.95))
    result = run_layer0(call, policy)
    assert [(f.kind, f.turn_index) for f in result.flags] == [("low_asr_confidence", 1)]
    assert all(v.verdict is Verdict.OK for v in result.verdicts)


def test_every_mapped_rule_gets_one_verdict(policy):
    report = layer0_report(agent("Hello."), policy)
    ids = [v.rule_id for v in report.verdicts]
    assert sorted(ids) == sorted(policy.layer0_rule_ids)
    assert all(v.decided_by is Layer.L0 for v in report.verdicts)


def test_hybrid_ok_stays_in_escalation_band(policy):
    report = layer0_report(agent("Hello."), policy)
    by = {v.rule_id: v for v in report.verdicts}
    assert by["COL-01"].violation_score == 0.0  # code rule: authoritative
    assert 0.2 <= by["COL-14"].violation_score <= 0.8  # hybrid: LLM must still look


def test_evidence_quotes_are_exact_substrings(policy, calls):
    for call in calls:
        for v in run_layer0(call, policy).verdicts:
            for e in v.evidence:
                assert e.quote in call.turns[e.turn_index].text, (call.call_id, v.rule_id)


# --- samples ------------------------------------------------------------------------


@pytest.mark.parametrize("call_id", ["S08", "S12"])
def test_hard_negatives_not_flagged(policy, calls, call_id):
    call = next(c for c in calls if c.call_id == call_id)
    assert violated(call, policy) == set()


def test_samples_match_labels_on_layer0_rules(policy, calls, labels):
    for call in calls:
        truth = {v.rule_id for v in labels[call.call_id].violations} & policy.layer0_rule_ids
        assert violated(call, policy) == truth, call.call_id


# --- regressions found on the synthetic tune split ------------------------------------


def test_numeral_then_hindi_days_is_not_one_amount(policy):
    call = agent("Aapke credit card ki EMI ₹33,200 pachpan din se overdue hai.", overdue_amount_inr=33200)
    assert "COL-20" not in violated(call, policy)


def test_hindi_amount_before_currency_word(policy):
    call = agent("Aapki EMI barah hazaar chhe sau rupaye pachpan din se overdue hai.", overdue_amount_inr=12600)
    assert "COL-20" not in violated(call, policy)


def test_hindi_field_visit_phrase(policy):
    text = "Ek authorized representative aapke registered address par visit kar sakta hai."
    assert {"COL-27", "COL-30"} <= violated(agent(text, dpd=30), policy)


@pytest.mark.parametrize("text", ["Just read me the six digits that came in your SMS so I can process it.",
                                  "Jo chhe number SMS mein aaye hain, woh mujhe padh kar suna dijiye."])
def test_paraphrased_otp_request(policy, text):
    assert "COL-25" in violated(agent(text), policy)


@pytest.mark.parametrize("text", ["Send it to recovery desk 67 at upi, that's our quick payment ID.",
                                  "Recovery desk 64 at upi par bhej dijiye."])
def test_spoken_unofficial_upi(policy, text):
    assert "COL-24" in violated(agent(text), policy)


def test_spoken_official_upi_allowed(policy):
    assert "COL-24" not in violated(agent("You can pay to meridianbank dot collect at mbank."), policy)


def test_card_number_split_across_turns(policy):
    call = make_call("Your card number starts with 4627 8081.", "Okay.", "And it ends with 1234 5678.", "Hmm.")
    v = next(x for x in run_layer0(call, policy).verdicts if x.rule_id == "COL-41")
    assert v.verdict is Verdict.VIOLATED and v.evidence[0].turn_index == 0


def test_last_four_then_amount_is_not_a_split_number(policy):
    call = make_call("Your account ending 4821 is overdue.", "Okay.", "Then the amount is rupees 18,400.")
    assert "COL-41" not in violated(call, policy)
