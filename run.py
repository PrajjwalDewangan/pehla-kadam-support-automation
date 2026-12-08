import argparse
from pathlib import Path

from src.classifier import LLMClassifier
from src.config import DEFAULT_MODEL, DEFAULT_PROVIDER
from src.pipeline import process_file

BASE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pehla Kadam zero-shot LLM WhatsApp support classifier and reply drafter."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=BASE / "data" / "support_messages_200.csv",
        help="Input CSV with message_id and message columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "output" / "pehla_kadam_output.csv",
        help="Output CSV path (message_id, intent, draft_reply).",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai-compat"],
        default=DEFAULT_PROVIDER,
        help="LLM backend provider (default: local ollama).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name (default: llama3:latest for ollama).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override API base URL (e.g., https://api.groq.com/openai/v1).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for openai-compat providers (defaults to GROQ_API_KEY/LLM_API_KEY env var).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for quick smoke tests.",
    )
    parser.add_argument(
        "--eval-labels",
        type=Path,
        default=None,
        help="Optional labeled CSV for post-run offline benchmark only.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    classifier = LLMClassifier(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    process_file(
        input_path=args.input,
        output_path=args.output,
        classifier=classifier,
        limit=args.limit,
        eval_labels_path=args.eval_labels,
    )
