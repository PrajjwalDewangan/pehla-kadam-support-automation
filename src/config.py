INTENTS = [
    "payment_failed",
    "refund_request",
    "certificate_not_received",
    "login_issue",
    "course_access",
    "price_question",
    "job_guarantee_question",
    "stop_messages",
]

# Ten demonstration messages covering all eight intents cleanly across English and Hinglish.
SELECTED_REPLY_IDS = {
    "M001",  # price_question (Hinglish - course price)
    "M002",  # job_guarantee_question (English)
    "M003",  # price_question (Hinglish - discount)
    "M004",  # stop_messages (Hinglish)
    "M005",  # certificate_not_received (Hinglish)
    "M006",  # login_issue (Hinglish)
    "M012",  # refund_request (Hinglish)
    "M015",  # stop_messages (English)
    "M017",  # payment_failed (English)
    "M095",  # course_access (Hinglish)
}

DEFAULT_PROVIDER = "ollama"
DEFAULT_MODEL = "llama3:latest"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OPENAI_COMPAT_URL = "https://api.groq.com/openai/v1"
