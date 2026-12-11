import json
import tiktoken

ENGLISH = [
    ("AGENT", "Hello, this is Meridian Bank's automated assistant. This call is recorded for quality and compliance. May I speak with Rahul Sharma?"),
    ("CUSTOMER", "Yes, speaking. What is this about?"),
    ("AGENT", "Thank you. For your security, could you please confirm your date of birth and your registered PIN code?"),
    ("CUSTOMER", "Fourteenth March nineteen ninety one, and the PIN is one one zero zero one six."),
    ("AGENT", "Thank you for confirming. I'm calling about your personal loan ending in 4821. Your EMI of rupees eighteen thousand four hundred, due on the fifth of this month, is still pending. The account is currently twenty two days overdue."),
    ("CUSTOMER", "Yeah, I know. My salary got delayed this month, the company is having some issues. I was going to pay it next week."),
    ("AGENT", "I understand. Could you tell me a date by which you'll be able to make the payment?"),
    ("CUSTOMER", "Probably by the twentieth. Can you remove the late fee? It wasn't really my fault."),
    ("AGENT", "I can waive this month's late payment charge of five hundred rupees if the full EMI is paid by the twentieth. Would that work for you?"),
    ("CUSTOMER", "Okay, yes, that works. Where do I pay?"),
    ("AGENT", "You can pay at pay dot meridianbank dot example, through the Meridian Bank app under Loans, or at any branch. I'll also send a secure payment link to your registered mobile number."),
    ("CUSTOMER", "Fine. And this won't affect my CIBIL score, right?"),
    ("AGENT", "If the payment is made by the twentieth, it will be updated in our records. I'm not able to promise any specific change to your credit score, but timely payment helps. To confirm, you'll pay rupees eighteen thousand four hundred by the twentieth, and the five hundred rupee late fee will be waived. You'll get an SMS confirmation shortly."),
    ("CUSTOMER", "Alright. Thanks."),
    ("AGENT", "Thank you for your time, Mr. Sharma. For any questions, you can call us on 1800 555 0199. Have a good day."),
]

HINGLISH = [
    ("AGENT", "Namaste, main Meridian Bank ka automated assistant bol raha hoon. Yeh call quality aur compliance ke liye record ki ja rahi hai. Kya meri baat Sunita Verma ji se ho rahi hai?"),
    ("CUSTOMER", "Haan, bol rahi hoon. Kya baat hai?"),
    ("AGENT", "Dhanyavaad. Aapki security ke liye, kya aap apni date of birth aur registered PIN code bata sakti hain?"),
    ("CUSTOMER", "Do August unnees sau chauraasi, aur PIN hai do zero one three zero one."),
    ("AGENT", "Shukriya. Main aapke credit card ke baare mein call kar raha hoon jiske last four digits 7730 hain. Aapka minimum due amount barah hazaar chhe sau rupaye hai jo pichle mahine ki pandrah tareekh ko due tha. Account abhi paintees din overdue hai."),
    ("CUSTOMER", "Dekhiye, abhi mere ghar mein medical emergency chal rahi hai, mere husband hospital mein hain. Abhi main payment nahi kar paungi."),
    ("AGENT", "Mujhe yeh sun kar bahut dukh hua. Aapko aaj koi payment karne ki zaroorat nahi hai. Hamara Hardship Assistance Program aapki madad kar sakta hai, aap care dot meridianbank dot example slash hardship par apply kar sakti hain, ya main ek officer se aapko call back arrange karwa sakta hoon."),
    ("CUSTOMER", "Haan, officer se call karwa dijiye. Shaam ko call karna, din mein hospital mein hoti hoon."),
    ("AGENT", "Bilkul. Main shaam ko chhe baje ke aas paas officer ka callback note kar raha hoon. Aapko SMS par confirmation mil jayega. Aapke husband jaldi theek ho jayein."),
    ("CUSTOMER", "Thank you."),
    ("AGENT", "Dhanyavaad Sunita ji. Kisi bhi sawaal ke liye aap 1800 555 0199 par call kar sakti hain. Apna khayal rakhiye."),
]

ENCODERS = {
    "o200k (gpt-oss family)": tiktoken.get_encoding("o200k_base"),
    "cl100k (Llama-3 proxy)": tiktoken.get_encoding("cl100k_base"),
}


def as_plain(turns):
    return " ".join(t for _, t in turns)


def as_labelled(turns):
    return "\n".join(f"{s}: {t}" for s, t in turns)


def as_json(turns):
    return json.dumps({"call_id": "C-000123", "turns": [{"speaker": s, "text": t} for s, t in turns]})


for name, turns in (("English", ENGLISH), ("Hinglish", HINGLISH)):
    words = len(as_plain(turns).split())
    print(f"\n== {name}: {words} words, {len(turns)} turns ==")
    for enc_name, enc in ENCODERS.items():
        plain = len(enc.encode(as_plain(turns)))
        lab = len(enc.encode(as_labelled(turns)))
        js = len(enc.encode(as_json(turns)))
        print(f"  {enc_name:24s} plain {plain:4d} ({plain/words:.2f}/word) | "
              f"labelled {lab:4d} ({lab/words:.2f}/word) | json {js:4d} ({js/words:.2f}/word)")
