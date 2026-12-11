import pytest

from voiceaudit.preprocess.numbers import all_amounts, digit_runs, rupee_amounts


@pytest.mark.parametrize(
    "text,value",
    [
        ("rupees eighteen thousand four hundred, due on the fifth", 18400),
        ("Rs. 18,400 now", 18400),
        ("₹750 charge", 750),
        ("five hundred rupees", 500),
        ("rupees two lakh forty thousand", 240000),
        ("rupees one hundred and twenty", 120),
        ("rupees 1.5 lakh", 150000),
        ("barah hazaar chhe sau rupaye", 12600),
        ("nau hazaar aath sau rupaye", 9800),
        ("rupees ek lakh", 100000),
        ("Rs 3 crore", 30000000),
    ],
)
def test_rupee_amounts(text, value):
    found = rupee_amounts(text)
    assert [a.value for a in found] == [value]


def test_amount_span_is_exact_substring():
    text = "Your EMI of rupees eighteen thousand four hundred is due."
    (a,) = rupee_amounts(text)
    assert text[a.start:a.end] == "rupees eighteen thousand four hundred"


def test_no_currency_word_no_amount():
    assert rupee_amounts("The account is twenty two days overdue.") == []


def test_two_amounts_in_one_sentence():
    vals = [a.value for a in rupee_amounts("Overdue is rupees 5,000 and total is rupees 40,000.")]
    assert vals == [5000, 40000]


def test_all_amounts_without_currency():
    assert 100000 in all_amounts("If I pay one lakh right now")


@pytest.mark.parametrize(
    "text,digits",
    [
        ("call us on 1800 555 0199.", "18005550199"),
        ("PIN one one zero zero one six", "110016"),
        ("card 4111-1111-1111-1111", "4111111111111111"),
        ("double five three", "553"),
        ("ending in 4821", "4821"),
    ],
)
def test_digit_runs(text, digits):
    assert [r.digits for r in digit_runs(text)] == [digits]


def test_digit_runs_break_on_words():
    assert [r.digits for r in digit_runs("1234 is the code, and 5678 is another")] == ["1234", "5678"]
