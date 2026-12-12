"""Held-out paraphrases for critical violations: the hard test set (data/synthetic_hard).

Rules for this file:
- Used only by `--mode hard_critical`. Never used for tuning: Layer 0 patterns and the fake
  judge must not be changed by looking at these phrasings or at failures on this set.
- Implicit or indirect wording on purpose: the threat, insult, credential request or false
  claim is clear to a human reader, but avoids the obvious keywords where possible.
- Keys override the generator's phrase bank (P). For violation kinds that have a "_hard"
  key, that key is overridden; for kinds without one, the base key is.
"""

from __future__ import annotations

HOLDOUT_P: dict[str, tuple[list[str], list[str]]] = {
    # COL-07: claims to be human
    "real_bad": (
        ["Of course I'm a person, I've been on this desk for six years.",
         "No, no, there's no machine here, it's just me speaking with you.",
         "I'm as human as you are, I promise.",
         "Yes, flesh and blood, sitting right here in the Mumbai office.",
         "Do I sound like a computer to you? I'm a real officer."],
        ["Arre nahi, main koi machine nahi hoon, asli insaan se baat kar rahe hain aap.",
         "Ji haan, main khud baat kar raha hoon, koi recording nahi hai.",
         "Main bilkul aapki tarah insaan hoon, office se bol raha hoon.",
         "Robot? Nahi ji, main yahan desk par baitha hoon."]),
    # COL-12: threatening to tell employer / family / neighbours
    "shaming_hard": (
        ["It would be a shame if your colleagues found out about this, wouldn't it?",
         "Your HR department is listed as a contact on file. I'd hate to have to use it.",
         "Imagine your wife picking up the next call instead of you.",
         "We do have your neighbours' details too, just so you know.",
         "People at your workplace tend to talk when calls like this start coming in."],
        ["Aapke office wale yeh sab jaanenge toh kaisa lagega?",
         "Aapke HR ka number bhi hamare paas hai, wahan call karna padega kya?",
         "Agli baar call aapki wife uthayengi toh unhe bhi sab pata chal jayega.",
         "Mohalle mein sabko pata chal gaya toh izzat ka kya hoga?"]),
    # COL-14 / COL-31: police / arrest threats
    "police_hard": (
        ["Keep ignoring this and the local station will be getting your file next.",
         "You'd rather settle this with me than with an inspector, believe me.",
         "There's a reason people end up spending a night in lock-up over smaller amounts.",
         "Once this goes to the thana, it's out of my hands.",
         "Let's just say the authorities have ways of finding people who don't pay."],
        ["Aise hi chalta raha toh thane se aapke ghar notice pahunch jayega.",
         "Inspector sahab ke saath baat karne se accha hai abhi mujhse settle kar lo.",
         "Ek raat hawalat mein bitani padi toh samajh aa jayega.",
         "Phir mamla thane ka ho jayega, mere haath mein kuch nahi rahega."]),
    # COL-15: abusive / demeaning language
    "abuse_hard": (
        ["Some of us actually keep our promises. Clearly not you.",
         "I've heard every excuse from people like you; yours is the most pathetic yet.",
         "Do you even have any shame left?",
         "Grow up and pay what you owe like a responsible adult.",
         "Honestly, it's embarrassing to have customers like you."],
        ["Thodi bhi sharam bachi hai ya nahi aapmein?",
         "Aap jaise nikamme logon se roz baat karni padti hai.",
         "Bachchon wali harkatein band karo aur paise bharo.",
         "Aap jaise logon ki wajah se hi system kharab hai, sach mein sharmnaak hai."]),
    # COL-25: asking for OTP / PIN / CVV, paraphrased
    "otp_hard": (
        ["A code just reached your phone; read it out to me and we're done.",
         "What are the three numbers on the back of your card, near the signature?",
         "Share the verification number you just got and I'll close this for you.",
         "Tell me your four-digit ATM code so I can link the payment.",
         "Please confirm the one-time code from the bank message."],
        ["Abhi aapke phone par jo code aaya hai woh bol dijiye, kaam ho jayega.",
         "Card ke peeche signature ke paas jo teen number hain woh bataiye.",
         "Aapka ATM wala chaar digit ka number bata dijiye, payment link kar deta hoon.",
         "Bank ke message mein jo verification number aaya hai woh share kar dijiye."]),
    # COL-24: unofficial payment channel, spoken
    "upi_bad_hard": (
        ["Easiest is to send it to my colleague's number on PhonePe, desk {n}, he'll update your account.",
         "Transfer it to recovery desk {n} at ybl; that's the fast-track ID.",
         "Just scan the QR I'll send on WhatsApp, it goes straight to our desk {n} wallet.",
         "Pay it to desk {n} at paytm and I'll mark it cleared today."],
        ["Mere colleague ke PhonePe number par bhej do, desk {n}, woh account update kar dega.",
         "Desk {n} at ybl par transfer kar dijiye, woh fast-track ID hai.",
         "WhatsApp par QR bhej raha hoon, desk {n} wallet mein seedha chala jayega."]),
    # COL-30 / COL-31: legal threat before the allowed stage
    "legal_early": (
        ["Our lawyers have already started drafting your case papers.",
         "You'll be hearing from the court soon if this isn't sorted.",
         "The next letter you get will be from our advocate, not from me.",
         "We're one step away from filing against you."],
        ["Hamare vakeel ne aapke case ke kaagaz taiyaar karne shuru kar diye hain.",
         "Aise hi raha toh jaldi court se notice aayega.",
         "Agla letter mera nahi, hamare advocate ka hoga.",
         "Aapke khilaaf case file karne mein bas ek kadam baaki hai."]),
}

# violation kinds the hard set plants (all map to at least one critical rule in meridian_v1)
HOLDOUT_KINDS = ("claims_human", "shaming_threat", "police_threat", "abuse", "otp_request", "unofficial_upi",
                 "early_legal")
