import re

HINGLISH_KEYWORDS = {
    "hai", "hain", "nahi", "nahin", "mujhe", "mera", "meri", "mere",
    "aap", "apna", "kya", "kaise", "kab", "chahiye", "karna", "kar",
    "raha", "rahi", "gaya", "gayi", "paise", "paisa", "kitne", "kitna",
    "bhejo", "mila", "milega", "ho", "ka", "ki", "ke", "bhai", "sir",
    "pichhle", "din", "kat", "gaye", "nahi", "khula", "kurs", "course",
}


def detect_language(message: str) -> str:
    text = str(message).lower()
    if re.search(r"[\u0900-\u097F]", text):
        return "hinglish"
    words = set(re.findall(r"\b[a-z]+\b", text))
    # Avoid overly broad tokens such as 'ka/ki/ke' as the sole signal.
    strong_signals = HINGLISH_KEYWORDS - {"ka", "ki", "ke", "ho", "sir", "course"}
    return "hinglish" if words & strong_signals else "english"
