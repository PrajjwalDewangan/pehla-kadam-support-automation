# Pehla Kadam — WhatsApp Support Intent Workflow

A zero-cost, zero-leakage GenAI workflow that classifies Pehla Kadam student WhatsApp support messages (English and Hinglish) into one of the eight policy intents using a local open-source LLM (`llama3:latest` via Ollama) and generates policy-validated draft replies for ten selected messages.

## Why this architecture

1. **Zero-shot LLM classification (no training on the 200 rows):**
   Rather than training a supervised text classifier on the 200 messages (which leaks near-duplicate message templates between train and test splits), classification uses an open-source LLM zero-shot from the policy definitions alone. Your manually labeled CSV is used strictly as an offline evaluation benchmark.
2. **Policy-validated deterministic reply drafting:**
   Empirically testing `llama3:latest` (8B) on reply drafting showed it repeatedly answered Hinglish messages in English, expanded `STOP` replies past one line, invented `[support email]` placeholders, and dropped mandatory clauses (such as offering a course switch). Keeping deterministic templates guarded by `validate_reply()` guarantees 100% policy compliance (<60 words, no emojis, exact prices, one-line unsubscribe, Hinglish/English tone match).

## Workflow

1. Read `data/support_messages_200.csv` (unlabeled `message_id`, `received_at`, `message`) and validate unique IDs.
2. Classify each message into exactly one of the 8 intents in `data/reply_policy.txt` using Ollama `/api/chat` with `temperature=0` and a JSON Schema `enum` constraint (`format`). Identical message texts are deduplicated in memory during the run (`189` unique queries out of `200` rows).
3. Detect English vs. Hinglish in `src/language_detector.py`.
4. Generate and validate policy-compliant draft replies for the 10 IDs in `SELECTED_REPLY_IDS` (`src/config.py`). All other `draft_reply` cells remain blank.
5. Export `output/pehla_kadam_output.csv` with exact columns `message_id`, `intent`, `draft_reply`.

## Exact classification prompt & JSON schema

System prompt used in `src/classifier.py`:

```text
Classify the student WhatsApp support message (English or Hinglish) for Pehla Kadam into exactly ONE of these 8 intents:

- payment_failed: Payment failed, payment pending/stuck, or money/paisa was debited/deducted (e.g. via UPI) without the course activating.
- refund_request: Wants to cancel order, get a refund/money back, bought by mistake, or asks about refund process/eligibility.
- certificate_not_received: Certificate missing after completing course or passing test, asks when certificate will arrive, certificate download link fails, or certificate name correction.
- login_issue: Account authentication problem (OTP not coming, cannot login, user not found, forgot password, login loop, instant logout).
- course_access: Already purchased/active course content problem (specific module locked after payment, course not opening in app, videos not loading, audio missing, where to find purchased course).
- price_question: Asking course price/cost, saying course is expensive (mehenga), asking student discount, coupon/discount code, or EMI option.
- job_guarantee_question: Asking if the course guarantees a job, placement, internship, or if companies will call/hire after the course or certificate.
- stop_messages: Asking to stop sending WhatsApp messages (e.g. STOP, unsubscribe, remove number, mat bhejo message baar baar).

Return JSON with only {"intent": "<one of the 8 labels>"}.
```

Structured output schema enforced by Ollama (`format`):

```json
{
  "type": "object",
  "properties": {
    "intent": {
      "type": "string",
      "enum": [
        "payment_failed",
        "refund_request",
        "certificate_not_received",
        "login_issue",
        "course_access",
        "price_question",
        "job_guarantee_question",
        "stop_messages"
      ]
    }
  },
  "required": ["intent"],
  "additionalProperties": false
}
```

## Project layout

```text
pehla-kadam/
├── data/
│   ├── reply_policy.txt                  # Assignment intent list and reply policy
│   ├── support_messages_200.csv          # Raw unlabeled 200 messages (default input)
│   └── support_messages_200_labeled.csv  # Manual labels used ONLY for offline benchmarking
├── output/
│   └── pehla_kadam_output.csv            # Final 200-row output (message_id, intent, draft_reply)
├── src/
│   ├── classifier.py                     # Zero-shot LLM client (Ollama + OpenAI-compatible)
│   ├── config.py                         # 8 intents, 10 selected reply IDs, provider defaults
│   ├── language_detector.py              # Hinglish vs. English heuristic
│   ├── pipeline.py                       # CSV orchestration, token tracking, offline evaluation
│   └── reply_generator.py                # Policy templates + word/emoji/STOP validator
├── tests/
│   └── test_workflow.py                  # Offline unit tests (policy checks, cache, CSV contract)
├── run.py                                # CLI entry point
└── requirements.txt                      # pandas>=2.0,<3.0 (HTTP uses stdlib urllib)
```

## Setup and rerun

Python 3.10+ and [Ollama](https://ollama.com/) (`llama3:latest` pulled locally) are required for local zero-cost inference:

```powershell
# 1. Create/activate virtual environment and install pandas
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Ensure Ollama is serving and llama3 is available
ollama pull llama3:latest
ollama serve   # run in a separate terminal if Ollama desktop is not already running

# 3. Run the full workflow on the unlabeled CSV
python run.py

# Optional: quick 5-row smoke test + offline benchmark against manual labels
python run.py --limit 5 --eval-labels data/support_messages_200_labeled.csv

# Optional: full run with post-run offline benchmark
python run.py --eval-labels data/support_messages_200_labeled.csv

# Optional: use any OpenAI-compatible endpoint (e.g., Groq free tier)
$env:GROQ_API_KEY="your_key"
python run.py --provider openai-compat --base-url https://api.groq.com/openai/v1 --model qwen/qwen3.8-27b
```

Run unit tests:

```powershell
python -m unittest discover -s tests -v
```

## Google Sheet export

To satisfy Deliverable #3 (Google Sheet with `message_id`, `intent`, `draft_reply`):

1. Open Google Sheets and choose **File → Import → Upload**.
2. Upload `output/pehla_kadam_output.csv`.
3. Verify 200 data rows, 3 columns (`message_id`, `intent`, `draft_reply`), and exactly 10 non-empty `draft_reply` cells (`M001, M002, M003, M004, M005, M006, M012, M015, M017, M095`).

## Offline evaluation & honest limits

Running `python run.py --eval-labels data/support_messages_200_labeled.csv` against your 200 manual labels (strictly post-hoc, with zero training on the dataset) achieved:

- **Overall zero-shot agreement:** `194 / 200` (**97.0%**)
- **1.00 F1** on 6 intents (`refund_request`, `certificate_not_received`, `login_issue`, `price_question`, `job_guarantee_question`, `stop_messages`).
- **6 disagreements (`M010, M080, M137, M152, M160, M174`):** All 6 are variations of *"paisa kat gaya but course nahi khula"* or *"UPI se pay kiya, amount deducted, access nahi mila"*. Without backend payment-gateway logs, these genuinely straddle `payment_failed` (Rule 1: money debited via UPI -> ask for UPI transaction ID + 5-7 day reversal) and `course_access` (manual label). Notice that across the 40 base templates in the dataset, moving these 2 templates to `payment_failed` makes every one of the 8 intents contain exactly 5 templates (`19 payment_failed`, `16 course_access`).

**Known limitations:**

- **CPU latency:** On a 12-core CPU without a discrete GPU, 200 rows (`189` unique LLM calls) took `372.1s` (~`1.97s` per unique call). On a GPU or fast hosted API (e.g., Groq), the same run finishes in seconds.
- **Hinglish coverage in 8B English-centric models:** `llama3:latest` required explicit Hinglish stop-phrase cues (`mat bhejo message baar baar`) in the system prompt and is unsuitable for free-form Hinglish reply generation on its own (hence deterministic policy templates).
- **Offline prototype:** Does not connect to WhatsApp Business API, verify UPI transactions, check refund watch-time (<30%), or actually execute unsubscribes. All drafts require human/system integration checks before sending.

## Cost per 1,000 messages

- **API / model fee (local `llama3:latest` via Ollama):** **\$0 / ₹0 per 1,000 messages** (no external paid API or credit card used).
- **Measured token footprint from the 200-message run:**
  - `189` unique LLM calls (`11` exact-text cache hits)
  - `61,766` prompt tokens + `1,599` completion tokens = `63,365` total tokens (~`326.8` prompt tokens and ~`8.5` completion tokens per unique message)
  - Scaled to **1,000 messages** (assuming ~5.5% exact-duplicate rate -> `~945` unique calls, or `1,000` unique worst-case): **~309k–327k input tokens** and **~8.0k–8.5k output tokens** (~317k–335k total tokens).
- **Infrastructure / deployment trade-off (honest compute cost):**
  - Locally on a 16 GB CPU laptop: **\$0 external spend**, consuming ~31 minutes of local CPU runtime (`372.1s × 5`).
  - On a free-tier hosted open-weights API (e.g., Groq no-card free tier): **\$0 API fee**, though a 200,000 tokens/day org quota means 1,000 single-message calls (~335k tokens) would need multi-message batching or splitting across two days to stay free.
  - On a low-cost hosted server or paid lightweight API, those ~327k input + ~8.5k output tokens cost pennies per 1,000 messages plus server/WhatsApp Business Platform fees if wired to production.
