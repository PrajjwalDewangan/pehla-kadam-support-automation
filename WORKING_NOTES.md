# Working Notes & Experiment Log — Pehla Kadam Support Automation

Raw experiment notes documenting what I tested, measured results, failures, and why the final workflow uses zero-shot `llama3:latest` classification plus policy-guarded reply templates.

---

## 1. Dataset Audit (`support_messages_200.csv`)

- **Rows:** 200 messages (`M001`–`M200`), mixed Hinglish and English.
- **Exact unique message strings:** 189 (11 exact duplicates).
- **Base templates after stripping prefixes/suffixes** (`Hi,`, `Hello sir,`, `Please help.`, `Pls reply`, `Urgent!!`, `Bhai`, `sir`, `asap`, `pls`, `thanks`, `!!`, `?`): **40 unique core phrasings**.
- **Manual label breakdown across 200 rows (`data/support_messages_200_labeled.csv`):**
  - `price_question`: 34 rows (5 templates)
  - `stop_messages`: 33 rows (5 templates)
  - `refund_request`: 26 rows (5 templates)
  - `login_issue`: 25 rows (5 templates)
  - `certificate_not_received`: 24 rows (5 templates)
  - `job_guarantee_question`: 23 rows (5 templates)
  - `course_access`: 22 rows (7 templates)
  - `payment_failed`: 13 rows (3 templates)
- **Dataset structure observation:** Six intents each have 5 base templates, while `payment_failed` has 3 and `course_access` has 7 (`3 + 7 = 10`). The two borderline templates—*"paisa kat gaya but course nahi khula"* (`M010`, `M152`, `M160`) and *"UPI se pay kiya, amount deducted, access nahi mila"* (`M080`, `M137`, `M174`)—sit directly between Rule 1 (`payment_failed` with money debited) and `course_access`.

---

## 2. Experiment 1 — TF-IDF + LinearSVC Baseline (Rejected)

**Setup tested:**
- `FeatureUnion` of word n-grams (`TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)`) and character n-grams (`TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)`) into `LinearSVC(class_weight="balanced", C=1.0)`.
- Split: exact-message deduplication (`189` rows) -> stratified 80/20 split (`151` train / `38` test, `random_state=42`).

**Results:**
- **80/20 held-out split (`38` rows):** `94.7%` accuracy (`36/38`), `0.94` macro F1 (`course_access` recall `0.60`, F1 `0.75`; `certificate_not_received` precision `0.67`, F1 `0.80`; all other 6 classes `1.00`).
- **Full 200-row run:** `198/200` (`99.0%`) vs. manual labels. Only 2 mistakes: **`M031`** (`"sir where do i find my purchased course pls"`) and **`M190`** (`"Please help. where do I find my purchased course pls"`) were both predicted as `certificate_not_received` because `"where"` correlated with `"Where is my certificate?"` and neither row landed in the training split.
- **Template-leakage stress test (5-fold `StratifiedGroupKFold` grouped by the 40 core templates):**
  Holding out entire base templates so train and test share no phrasing families dropped accuracy from **`94.7%` down to `60.5%`** (fold accuracies: `0.667, 0.474, 0.605, 0.525, 0.75`; mean `0.604`; macro F1 `0.59`; `course_access` F1 `0.12`).
  - *"after certificate will companies call me"* (`job_guarantee_question`, 5 rows) -> predicted `certificate_not_received`
  - *"course khul nahi raha app me"* (`course_access`, 5 rows) -> predicted `login_issue`
  - *"module 3 locked even after payment"* (`course_access`, 6 rows) -> predicted `payment_failed`
  - *"please cancel my order and return my money"* (`refund_request`, 7 rows) -> predicted `stop_messages`
  - *"data analytics course itna mehenga kyun hai"* (`price_question`, 7 rows) -> predicted `course_access`
- **Reproducibility issue:** Pickling the pipeline under `scikit-learn 1.8.0` triggered five `InconsistentVersionWarning` warnings when loaded under `.venv` (`scikit-learn 1.9.1`).

**Why rejected:**
1. Predicting back on the same 200 manually labeled rows uses training data in evaluation (~75% in-sample rows plus near-duplicate wrappers).
2. Generalization collapses (`60.5%`) on genuinely unseen phrasings (`M031`, `M190`, and the grouped CV failures).
3. Adding a new intent or modifying rules live on a call requires collecting and relabeling training examples instead of editing a prompt.

---

## 3. Experiment 2 — Zero-Shot Open-Source LLM via Local Ollama (`llama3:latest`)

**Environment:** 12-core CPU, 16 GB RAM, no discrete GPU; Ollama `0.31.2` running `llama3:latest` (`8.0B`, `Q4_0`) locally at `$0` API cost. Note: on Windows headless sessions the Ollama desktop UI failed to init, so running `ollama serve` directly was required.

### Prompting & Batching Trials

| Run | Mode | Sample | Speed | Agreement vs. manual labels | Key observation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2A | Batch of 20 | 20 tricky rows | `70.77s` (cold) | `18/20` (90.0%) | Fixed `M031`; routed `M010`, `M080` to `payment_failed` |
| 2B | 2 batches of 20 | 40 core templates | `113.01s` (`59.87s` + `53.14s`) | `39/40` (97.5%) | Batch attention drift: `M061` ("module 3 locked") drifted to `login_issue` |
| 2C | Single vs. 10-batch | 10 tricky rows | `25.18s` single / `24.64s` batch | `8/10` single / `7/10` batch | Batching misclassified `M144` ("audio missing"); single mode failed pure-Hindi `M004` ("mat bhejo message") without Hinglish gloss |
| 2D | Single-message KV-cached + Hinglish cues (`num_ctx=1024`) | 40 core templates | `77.67s` (`1.94s/msg`) | `38/40` (95.0%) | Fixed `M004`, `M061`, `M144`, `M031`; only `M010` & `M080` stayed `payment_failed` |

### Final Full 200-Row Run (`data/support_messages_200.csv`, zero labels seen)

- **Command:** `python run.py --eval-labels data/support_messages_200_labeled.csv`
- **Runtime:** `372.1s` (~6.2 minutes) for 200 rows (`189` unique LLM calls, `11` exact-text cache hits).
- **Measured tokens:** `61,766` prompt tokens + `1,599` completion tokens = `63,365` total tokens (~`326.8` prompt and ~`8.5` completion tokens per unique call).
- **Offline agreement vs. manual labels:** **`194/200` (`97.0%`)**.
  - **1.00 F1** on 6 intents: `refund_request` (`n=26`), `certificate_not_received` (`n=24`), `login_issue` (`n=25`), `price_question` (`n=34`), `job_guarantee_question` (`n=23`), `stop_messages` (`n=33`).
  - `M031` and `M190` (`"where do i find my purchased course pls"`) fixed to `course_access`.
  - **All 6 disagreements (`M010`, `M080`, `M137`, `M152`, `M160`, `M174`):** `"paisa kat gaya but course nahi khula"` and `"UPI se pay kiya, amount deducted, access nahi mila"` predicted as `payment_failed` (`P=0.68, R=1.00, F1=0.81`) instead of manual label `course_access` (`P=1.00, R=0.73, F1=0.84`). Kept `payment_failed` because Rule 1 explicitly asks for the UPI transaction ID and 5-7 working day auto-reversal when money is debited.

---

## 4. Experiment 3 — LLM Reply Drafting vs. Policy-Guarded Templates

Tested `llama3:latest` drafting the 10 showcase replies directly from `reply_policy.txt` (`59.25s` total):

- **Rule 7 failure (language matching):** Replied in English to all 7 Hinglish inputs (`M001`, `M003`, `M004`, `M005`, `M006`, `M012`, `M095`).
- **Rule 6 failure (`STOP` one line):** `M004` wrote 27 words across 3 sentences instead of one line.
- **Hallucinations / omissions:** `M006` emitted literal `[support email]`; `M002` claimed *"students have reported positive outcomes"* and assumed *"Data Analytics"*; `M012` dropped the course-switch offer and asked for a UPI transaction ID.

**Final design decision:** Keep `llama3:latest` strictly for intent classification, and generate drafts with deterministic English/Hinglish templates in `src/reply_generator.py` + `src/language_detector.py` (`99` Hinglish / `90` English detected across the 189 unique strings) enforced by `validate_reply()` (`<60` words, max `42` on `M012`, zero emojis, exact `Rs 249` / `Rs 1,499` prices, single-line `STOP`). Replaced `M010` and `M007` in the 10 selected drafts with `M095` and `M015` to cover all 8 intents cleanly across English and Hinglish.

---

## 5. Cost Math & Verification

- **Local API cost:** **\$0 / ₹0 per 1,000 messages** (offline `llama3:latest` via Ollama).
- **Token scaling (from 200-row measurement):** `~309k–327k` prompt tokens and `~8.0k–8.5k` completion tokens per 1,000 messages (~5.5% dedup vs. 0% dedup).
- **Compute / cloud alternatives:**
  - Local 12-core CPU runtime: ~31 minutes per 1,000 messages (`372.1s × 5`).
  - Groq no-credit-card free tier (`--provider openai-compat`): **\$0 API fee**, though single-message runs (~335k tokens) exceed the 200k tokens/day cap unless batched or split across two days.
  - Lightweight commercial API reference (Gemini 3.1 Flash-Lite at `$0.25/1M` input, `$1.50/1M` output): ~\$0.09–\$0.12 per 1,000 single-message calls, or ~\$0.03 batched.
- **Automated test verification:** `python -m unittest discover -s tests -v` passed 7/7 tests in `0.062s` (`tests/test_workflow.py`), verifying policy validation, one-line STOP, exact-text deduplication caching, and the 200-row output CSV schema (`message_id`, `intent`, `draft_reply`, 10 drafts).
