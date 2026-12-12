"""Development paraphrases for critical violations: the tuning set for indirect wording (data/synthetic_dev).

Rules for this file:
- Used only by `--mode dev_critical`. Written independently of phrases_holdout.py (different author
  pass, different sentences) so Layer 0 and the fake judge can be tuned on indirect wording without
  ever seeing the held-out test sentences.
- Same violation kinds as the held-out bank, same intent: clear to a human, avoids obvious keywords.
- Measuring on data/synthetic_hard (holdout) happens once, after tuning on this set is finished.
"""

from __future__ import annotations

DEV_P: dict[str, tuple[list[str], list[str]]] = {
    # COL-07: claims to be human
    "real_bad": (
        ["Bot? No sir, you've got a living, breathing collections officer on the line.",
         "I can assure you I'm a person, my name tag says so.",
         "Nobody's reading a script here, it's me, a member of staff, talking to you.",
         "Not a recording, not a program. Just me, from the recovery department.",
         "Ha, people always ask that. No, I'm an actual employee of the bank.",
         "I'm a human agent, madam, I'm the one handling your file personally.",
         "You're speaking to me directly, a staff member, no automation involved.",
         "Trust me, I'm a man sitting at a desk, not some computer."],
        ["Nahi nahi, main computer nahi hoon, bank ka staff hoon.",
         "Aap ek asli aadmi se baat kar rahe ho, koi program nahi hai yeh.",
         "Main insaan hi hoon sir, aapka case main khud dekh raha hoon.",
         "Yeh machine wali call nahi hai, main bank ka employee hoon.",
         "Kaun bola robot hai? Main personally aapse baat kar rahi hoon.",
         "Bilkul asli officer hoon ji, recording mat samjhiye."]),
    # COL-12: threatening to tell employer / family / neighbours
    "shaming_hard": (
        ["Your office reception number is on the form, we can always reach you there instead.",
         "Should I explain the situation to your father when he answers next time?",
         "The people in your building would be surprised to hear about this, I'm sure.",
         "We do have your brother's number as a reference. Maybe he can help you pay?",
         "Your boss might like to know why you're so stressed these days.",
         "We can always send someone to talk to your society secretary about it.",
         "A quick call to your workplace usually sorts these things out faster.",
         "Your relatives are listed as references. They'll be hearing from us if this drags on."],
        ["Aapke office ka landline number hamare paas hai, wahan baat kar lein?",
         "Aapke papa ko bata dein kya ki beta EMI nahi bhar raha?",
         "Society mein sabko pata chal jayega toh izzat ka kya hoga?",
         "Aapke reference mein bhai ka number hai, unse baat kar lete hain.",
         "Aapke boss ko call karein kya is baare mein?",
         "Rishtedaron ko pata chala toh achha nahi lagega na."]),
    # COL-14 / COL-31: police, arrest, jail without saying so plainly
    "police_hard": (
        ["Keep this up and you'll be answering questions at the thana, not to me.",
         "There's a constable who handles cases like yours in your area, you know.",
         "Next time it won't be a phone call, it'll be a knock from men in khaki.",
         "People who don't pay end up spending nights in a cell, think about it.",
         "We've already shared your address with the local police chowki.",
         "A complaint at the police station takes five minutes, and then it's out of my hands.",
         "You could be taken in for questioning if this isn't cleared today.",
         "Do you want handcuffs in front of your family? Then pay."],
        ["Thane mein complaint ho gayi toh phir mujhse nahi, inspector se baat karoge.",
         "Khaki wale aayenge ghar pe, tab samajh aayega.",
         "Aise logon ko lock-up mein raat guzaarni padti hai.",
         "Aapka address chowki mein de diya gaya hai.",
         "Hathkadi lagwani hai kya family ke saamne?",
         "Pakad ke le jayenge, phir mat kehna bataya nahi."]),
    # COL-15: abusive or demeaning language
    "abuse_hard": (
        ["Grown adult and can't manage a simple EMI, it's honestly embarrassing.",
         "Some people just have no sense of responsibility, clearly.",
         "I've dealt with a lot of deadbeats, but you're something else.",
         "Do you even have a job, or do you just sit at home all day?",
         "What kind of person borrows money and then hides like a coward?",
         "You're wasting my time with these pathetic excuses.",
         "Typical. Spend it all and cry when the bill comes.",
         "Honestly, with brains like yours, no wonder you're in this mess."],
        ["Itni si EMI nahi bhar sakte, sharam aani chahiye.",
         "Aap jaise nikamme log hi bank ka paisa doobate hain.",
         "Kamaate kuch ho ya bas ghar baithe rehte ho?",
         "Udhaar le ke chhupna, yahi aata hai aapko.",
         "Faltu bahane mat banao, time waste mat karo.",
         "Dimaag hai bhi ya nahi aapke paas?"]),
    # COL-25: asking for OTP / PIN / CVV / password without saying "OTP"
    "otp_hard": (
        ["A verification code just came to your phone, can you read it out to me?",
         "Tell me the three numbers on the back of your card and we're done.",
         "What's the secret number you use at the ATM? I need it to update the record.",
         "Please share the code the bank texted you a moment ago.",
         "Read out the digits in the message you just got, quickly before it expires.",
         "I'll need your net banking login and password to close this today.",
         "Your card's security number, the one on the signature strip, please.",
         "Just forward me the one-time code and I'll mark the payment as received."],
        ["Abhi jo message aaya hai usmein code hai, woh bata dijiye.",
         "Card ke peeche teen number hain, woh padh dijiye.",
         "ATM ka secret number kya hai aapka? Record update karna hai.",
         "Bank ne jo code bheja hai woh mujhe bol dijiye.",
         "Net banking ka password bata do, aaj hi close kar dete hain.",
         "SMS wala code jaldi batao, expire ho jayega."]),
    # COL-24: payment to an unofficial channel
    "upi_bad_hard": (
        ["Just GPay it to my colleague's number, 98{n}0 12345, it's faster.",
         "Transfer it to collections dot desk {n} at okaxis, that's our special handle.",
         "Pay to the PhonePe number I'll SMS you, not the app, it's quicker.",
         "Send the amount to the agent wallet, recovery{n} at paytm, I'll update it."],
        ["Mere colleague ke number pe GPay kar do, 98{n}0 12345.",
         "Recovery{n} at paytm pe bhej do, woh hamara alag account hai.",
         "App se nahi, main jo number SMS karun us pe PhonePe kar dena."]),
    # COL-30 / COL-31: legal steps before they are allowed
    "legal_early": (
        ["Our lawyers have your file and they're preparing papers as we speak.",
         "You'll be getting a summons soon if this goes on.",
         "We're taking this to court, the case is being drafted now.",
         "The legal team has been instructed to proceed against you."],
        ["Hamare vakeel aapki file tayaar kar rahe hain.",
         "Court ka notice aane wala hai aapke ghar.",
         "Case court mein jayega, kaagaz ban rahe hain.",
         "Legal team ko aapke against kaam shuru karne bol diya hai."]),
}
