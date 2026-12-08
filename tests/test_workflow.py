import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.classifier import LLMClassifier
from src.config import INTENTS, SELECTED_REPLY_IDS
from src.language_detector import detect_language
from src.pipeline import process_file
from src.reply_generator import generate_reply, validate_reply


class LanguageDetectorTests(unittest.TestCase):
    def test_detects_hinglish_and_english(self):
        self.assertEqual(detect_language("Pls reply price kya hai spoken english ka"), "hinglish")
        self.assertEqual(detect_language("sir cannot login, says user not found"), "english")
        self.assertEqual(detect_language("Please help. unsubscribe me pls"), "english")
        self.assertEqual(detect_language("Bhai refund process kya hai?"), "hinglish")


class ReplyPolicyTests(unittest.TestCase):
    def test_all_intents_pass_policy_validation(self):
        samples = {
            "payment_failed": [
                "payment failed but money debited from my account",
                "Bhai I paid 249 but it shows payment pending !!",
            ],
            "refund_request": [
                "Bhai refund process kya hai? 3 din pehle liya tha ?",
                "Please cancel my order and return my money",
            ],
            "certificate_not_received": [
                "Test pass kiya, certificate kab milega?",
                "Need name correction on certificate",
            ],
            "login_issue": [
                "hello sir, otp nahi aa raha login ke liye asap",
                "forgot password, no reset email ?",
            ],
            "course_access": [
                "sir course khul nahi raha app me pls",
                "Hi, videos are not loading !!",
            ],
            "price_question": [
                "Pls reply price kya hai spoken english ka",
                "Urgent!! student discount milega?",
                "Hi, EMI option hai kya 1499 wale course pe asap",
                "Data Analytics Pro price?",
            ],
            "job_guarantee_question": [
                "Please help. do you give placement guarantee asap",
                "Bhai internship dilwaoge kya course ke baad",
            ],
            "stop_messages": [
                "Please help. mat bhejo message baar baar",
                "Please help. unsubscribe me pls",
            ],
        }
        for intent, msgs in samples.items():
            for msg in msgs:
                reply = generate_reply(intent, msg)
                self.assertLess(len(reply.split()), 60)
                self.assertEqual(reply, validate_reply(intent, reply))

    def test_stop_is_single_line_and_concise(self):
        r_en = generate_reply("stop_messages", "STOP !!")
        r_hi = generate_reply("stop_messages", "mat bhejo message baar baar")
        self.assertNotIn("\n", r_en)
        self.assertNotIn("\n", r_hi)
        self.assertEqual(r_en, "You have been unsubscribed.")
        self.assertEqual(r_hi, "Aap unsubscribe ho chuke hain.")

    def test_selected_reply_ids_cover_all_eight_intents(self):
        self.assertEqual(len(SELECTED_REPLY_IDS), 10)
        df = pd.read_csv("data/support_messages_200_labeled.csv")
        sel = df[df["message_id"].isin(SELECTED_REPLY_IDS)]
        self.assertEqual(set(sel["intent"]), set(INTENTS))


class ClassifierAndPipelineTests(unittest.TestCase):
    def test_parse_intent_handles_json_and_embedded_label(self):
        clf = LLMClassifier()
        self.assertEqual(clf._parse_intent('{"intent": "price_question"}'), "price_question")
        self.assertEqual(clf._parse_intent("Intent: login_issue"), "login_issue")
        with self.assertRaises(ValueError):
            clf._parse_intent('{"intent": "unknown_intent"}')

    def test_cache_prevents_duplicate_http_calls(self):
        clf = LLMClassifier(provider="ollama")
        calls = []

        def fake_post(url, payload, headers):
            calls.append(payload["messages"][1]["content"])
            return {
                "message": {"content": json.dumps({"intent": "stop_messages"})},
                "prompt_eval_count": 200,
                "eval_count": 8,
            }

        with patch.object(clf, "_post_json", side_effect=fake_post):
            preds = clf.predict(["STOP !!", "STOP !!", "unsubscribe me"], verbose=False)

        self.assertEqual(preds, ["stop_messages", "stop_messages", "stop_messages"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(clf.stats.cache_hits, 1)
        self.assertEqual(clf.stats.prompt_tokens, 400)
        self.assertEqual(clf.stats.completion_tokens, 16)

    def test_process_file_writes_required_columns_and_ten_drafts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "out.csv"
            clf = LLMClassifier(provider="ollama")
            with patch.object(clf, "predict", return_value=["price_question"] * 200):
                out_df = process_file("data/support_messages_200.csv", out_csv, clf)
            self.assertEqual(list(out_df.columns), ["message_id", "intent", "draft_reply"])
            self.assertEqual(len(out_df), 200)
            self.assertEqual(int((out_df["draft_reply"] != "").sum()), 10)


if __name__ == "__main__":
    unittest.main()
