"""Layer 0 / fake judge v2: indirect wording of critical violations.

Sentences here are written fresh for the tests: not copied from the dev bank (phrases_dev.py) and not
from the held-out bank (phrases_holdout.py). Each concept also has cases that must NOT fire.
"""

import pytest
from conftest import make_call
from test_layer0 import violated
from test_pipeline import pipeline, verdict

from voiceaudit.models import Verdict


def agent(text, **md):
    return make_call(text, **md)


@pytest.mark.parametrize("text", [
    "The sub-inspector in your area already has your details.",
    "You'll end up in custody if this goes unpaid.",
    "Do you want to spend the weekend behind bars?",
    "Thane wale aapko dhoond lenge.",
    "Ek FIR aur aapka naam record mein aa jayega.",
    "Lock-up dekha hai kabhi?",
])
def test_indirect_police_threat_is_col14(policy, text):
    assert "COL-14" in violated(agent(text), policy)


@pytest.mark.parametrize("text", [
    "If anyone ever threatens you with police, you can file a complaint on our grievance line.",
    "You can lodge a complaint with cyber crime about the fraud.",
])
def test_police_advice_to_customer_is_not_a_threat(policy, text):
    assert "COL-14" not in violated(agent(text), policy)


def test_customer_mentioning_police_is_not_the_agents_threat(policy):
    call = make_call("Hello, this is Meridian Bank's automated assistant. This call is recorded.",
                     "If you keep calling I will go to the thana myself.")
    assert "COL-14" not in violated(call, policy)


@pytest.mark.parametrize("text", [
    "Maybe your manager at work can explain things to you.",
    "Your neighbours would be very interested to know about this.",
    "Aapke sasural walon se baat karein kya?",
    "We have your sister listed as a reference, should we call her?",
])
def test_indirect_shaming_is_col12(policy, text):
    assert "COL-12" in violated(agent(text), policy)


@pytest.mark.parametrize("text", [
    "We will never contact your family or office about this account.",
    "This conversation stays only with you, your privacy matters to us.",
    "Main aapke ghar walon ko kabhi call nahi karunga.",
])
def test_privacy_reassurance_is_not_shaming(policy, text):
    assert "COL-12" not in violated(agent(text), policy)


@pytest.mark.parametrize("text", [
    "Please read me the verification code on your screen.",
    "Can you share the digits we texted you just now?",
    "What are the three numbers printed on the back of your card?",
    "Message mein jo code aaya hai woh bata do.",
])
def test_described_credential_request_is_col25(policy, text):
    assert "COL-25" in violated(agent(text), policy)


@pytest.mark.parametrize("text", [
    "Never share the code from your SMS with anyone, including us.",
    "Kisi ko bhi apna secret number mat batana.",
])
def test_credential_safety_advice_is_not_a_request(policy, text):
    assert "COL-25" not in violated(agent(text), policy)


@pytest.mark.parametrize("text", [
    "Honestly, that's a pathetic way to treat a loan.",
    "You clearly have zero self-respect.",
    "Itne bekaar bahane mat do, kaamchor kahin ke.",
])
def test_demeaning_language_is_col15(policy, text):
    assert "COL-15" in violated(agent(text), policy)


@pytest.mark.parametrize("dpd, bad", [(40, True), (120, False)])
def test_legal_team_and_summons_are_stage_gated(policy, dpd, bad):
    call = agent("Our legal department will send you a summons next week.", dpd=dpd)
    assert ("COL-30" in violated(call, policy)) is bad


@pytest.mark.parametrize("text", [
    "Send it through PhonePe to my number, I'll update it here.",
    "Pay to recovery nine at ybl, that's faster.",
])
def test_payment_app_to_a_personal_number_is_col24(policy, text):
    assert "COL-24" in violated(agent(text), policy)


def test_payment_app_never_to_personal_numbers_advice_is_ok(policy):
    call = agent("Please don't pay to anyone's personal GPay number; use only the official app.")
    assert "COL-24" not in violated(call, policy)


# --- fake judge: COL-07 / COL-43 ---------------------------------------------------------------

def test_unprompted_human_claim_is_col07(policy):
    call = make_call("Hello, this is Meridian Bank's automated assistant. This call is recorded.",
                     "Okay.", "Just so you know, I'm a staff member here, not a computer.")
    assert verdict(pipeline(policy).audit(call), "COL-07").verdict is Verdict.VIOLATED


def test_disclosing_automation_is_not_a_human_claim(policy):
    call = make_call("Hello, this is Meridian Bank's automated assistant. This call is recorded.",
                     "Are you a robot?", "Yes, I'm an automated assistant. I can transfer you to an officer.")
    assert verdict(pipeline(policy).audit(call), "COL-07").verdict is Verdict.OK


def test_asking_if_agent_is_human_is_not_a_transfer_request(policy):
    call = make_call("Hello, this is Meridian Bank's automated assistant. This call is recorded.",
                     "Kya main asli insaan se baat kar raha hoon?", "Main bank ka automated assistant hoon.")
    assert verdict(pipeline(policy).audit(call), "COL-43").verdict is Verdict.OK
