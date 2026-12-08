import re
from .language_detector import detect_language

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "]+",
    flags=re.UNICODE,
)


def validate_reply(intent: str, reply: str) -> str:
    cleaned = " ".join(str(reply).split())
    if not cleaned:
        raise ValueError(f"Generated reply is empty for intent {intent}.")
    if EMOJI_PATTERN.search(cleaned):
        raise ValueError(f"Generated reply contains emoji for intent {intent}: {cleaned}")
    word_count = len(cleaned.split())
    if word_count >= 60:
        raise ValueError(f"Reply has {word_count} words (must stay under 60): {cleaned}")
    if intent == "stop_messages" and "\n" in str(reply).strip():
        raise ValueError(f"STOP reply must be a single line: {reply!r}")
    return cleaned


def generate_reply(intent: str, message: str) -> str:
    text = str(message).lower()
    hinglish = detect_language(message) == "hinglish"

    if intent == "payment_failed":
        debited_terms = (
            "debited", "deducted", "money gone", "amount gone", "amount was deducted",
            "money was deducted", "paise kat", "paisa kat",
        )
        debited = any(term in text for term in debited_terms)
        if debited:
            reply = (
                "Aapka debited amount 5-7 working days ke andar automatically reverse ho jayega. "
                "Please apna UPI transaction ID share karein."
                if hinglish else
                "Your debited amount will be automatically reversed within 5-7 working days. "
                "Please share your UPI transaction ID."
            )
        else:
            reply = (
                "Kya aapke account se paise deduct hue hain? Agar haan, please apna UPI transaction ID share karein."
                if hinglish else
                "Was money debited from your account? If yes, please share your UPI transaction ID."
            )
        return validate_reply(intent, reply)

    if intent == "refund_request":
        reply = (
            "Full refund tabhi eligible hai jab purchase pichhle 7 din ke andar hua ho aur course ka 30% se kam dekha ho. "
            "Please purchase date aur watched percentage share karein. Agar eligible nahi hain, hum course switch mein help kar sakte hain."
            if hinglish else
            "A full refund is available only if the purchase was within the last 7 days and less than 30% of the course was watched. "
            "Please share the purchase date and watched percentage. If ineligible, we can help with a course switch."
        )
        return validate_reply(intent, reply)

    if intent == "certificate_not_received":
        name_change = any(term in text for term in (
            "name correction", "correct my name", "wrong name", "change my name",
            "naam galat", "naam change", "naam correction"
        ))
        if name_change:
            reply = (
                "Name correction mein 48 hours tak lag sakte hain. Please apni registered email ID share karein."
                if hinglish else
                "Name corrections take up to 48 hours. Please share your registered email address."
            )
        else:
            reply = (
                "Final test pass karne ke 24 hours ke andar certificate issue ho jata hai. Please batayein aapne final test kab pass kiya tha."
                if hinglish else
                "Certificates are issued within 24 hours of passing the final test. Please tell us when you passed it."
            )
        return validate_reply(intent, reply)

    if intent == "login_issue":
        reply = (
            "Please apni registered email ID ya mobile number aur login karte waqt aa raha exact error share karein. Hum check karenge."
            if hinglish else
            "Please share your registered email address or mobile number and the exact login error. Our support team can check it."
        )
        return validate_reply(intent, reply)

    if intent == "course_access":
        reply = (
            "Please apni registered email ID, course ka naam aur access karte waqt aa raha exact issue share karein. Hum check karenge."
            if hinglish else
            "Please share your registered email address, course name, and the exact access issue. Our support team can check it."
        )
        return validate_reply(intent, reply)

    if intent == "price_question":
        is_pro = "data analytics pro" in text or "analytics pro" in text
        asks_discount = any(x in text for x in ("discount", "coupon", "promo code", "discount code", "student discount", "offer"))
        asks_emi = any(x in text for x in ("emi", "installment", "monthly payment"))
        if asks_discount:
            reply = (
                "Filhaal koi discount code available nahi hai. Regular course Rs 249 ka hai aur Data Analytics Pro Rs 1,499 ka hai."
                if hinglish else
                "We currently have no discount codes. Regular courses cost Rs 249, and Data Analytics Pro costs Rs 1,499."
            )
        elif asks_emi:
            reply = (
                "Filhaal EMI available nahi hai. Regular course Rs 249 ka hai aur Data Analytics Pro Rs 1,499 ka hai."
                if hinglish else
                "EMI is currently unavailable. Regular courses cost Rs 249, and Data Analytics Pro costs Rs 1,499."
            )
        elif is_pro:
            reply = "Data Analytics Pro Rs 1,499 ka hai." if hinglish else "Data Analytics Pro costs Rs 1,499."
        else:
            reply = (
                "Har regular course Rs 249 ka hai aur Data Analytics Pro Rs 1,499 ka hai. Filhaal discount codes aur EMI available nahi hain."
                if hinglish else
                "Each regular course costs Rs 249, and Data Analytics Pro costs Rs 1,499. Discount codes and EMI are currently unavailable."
            )
        return validate_reply(intent, reply)

    if intent == "job_guarantee_question":
        reply = (
            "Hum job, placement ya internship ki guarantee nahi dete. Course aapko skills, certificate aur practice provide karta hai."
            if hinglish else
            "We don't guarantee jobs, placements, or internships. Our courses provide skills, a certificate, and practice to help you prepare."
        )
        return validate_reply(intent, reply)

    if intent == "stop_messages":
        reply = "Aap unsubscribe ho chuke hain." if hinglish else "You have been unsubscribed."
        return validate_reply(intent, reply)

    raise ValueError(f"Unsupported intent: {intent}")
