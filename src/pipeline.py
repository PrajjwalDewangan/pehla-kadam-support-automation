from pathlib import Path
import time
import pandas as pd

from .classifier import LLMClassifier
from .config import INTENTS, SELECTED_REPLY_IDS
from .reply_generator import generate_reply


def evaluate_predictions(output: pd.DataFrame, labels_path: str | Path) -> None:
    labels_df = pd.read_csv(labels_path)
    merged = output.merge(
        labels_df[["message_id", "message", "intent"]],
        on="message_id",
        suffixes=("_pred", "_true"),
    )
    correct = int((merged["intent_pred"] == merged["intent_true"]).sum())
    total = len(merged)
    print(f"\nOffline benchmark vs {Path(labels_path).name}: {correct}/{total} ({correct/total:.1%})")
    for intent in INTENTS:
        tp = int(((merged["intent_pred"] == intent) & (merged["intent_true"] == intent)).sum())
        fp = int(((merged["intent_pred"] == intent) & (merged["intent_true"] != intent)).sum())
        fn = int(((merged["intent_pred"] != intent) & (merged["intent_true"] == intent)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        sup = int((merged["intent_true"] == intent).sum())
        print(f"  {intent:25s} P={prec:.2f} R={rec:.2f} F1={f1:.2f} (n={sup})")

    diffs = merged[merged["intent_pred"] != merged["intent_true"]]
    if not diffs.empty:
        print(f"\nDisagreements ({len(diffs)}):")
        for _, r in diffs.iterrows():
            print(
                f"  {r['message_id']} | label={r['intent_true']} | pred={r['intent_pred']} | {r['message']}"
            )


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    classifier: LLMClassifier,
    limit: int | None = None,
    eval_labels_path: str | Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    required = {"message_id", "message"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
    if df["message_id"].isna().any() or df["message_id"].duplicated().any():
        raise ValueError("message_id must be present and unique for every row.")

    if limit is not None:
        df = df.head(limit).copy()

    messages = df["message"].fillna("").astype(str)
    t0 = time.time()
    intents = classifier.predict(messages, verbose=True)
    elapsed = time.time() - t0

    output = pd.DataFrame({
        "message_id": df["message_id"].astype(str),
        "intent": intents,
        "draft_reply": "",
    })
    for idx, row in output.iterrows():
        if row["message_id"] in SELECTED_REPLY_IDS:
            output.at[idx, "draft_reply"] = generate_reply(
                row["intent"], messages.iloc[idx]
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")

    stats = classifier.stats
    print(f"\nProcessed messages: {len(output)} in {elapsed:.1f}s")
    print(f"Unique LLM queries: {stats.unique_messages_queried} (cache hits: {stats.cache_hits})")
    print(
        f"Tokens used: prompt={stats.prompt_tokens}, completion={stats.completion_tokens}, "
        f"total={stats.prompt_tokens + stats.completion_tokens}"
    )
    print(f"Draft replies generated: {int((output['draft_reply'] != '').sum())}")
    print(f"Output saved: {output_path}")

    if eval_labels_path:
        evaluate_predictions(output, eval_labels_path)

    return output
