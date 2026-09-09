from __future__ import annotations

import json
from types import SimpleNamespace

from backend.app.services import quality_evaluation as quality


def test_content_rules_catch_wrong_price_and_unapproved_link():
    score = quality.grade_answer_content(
        "Total HKD 480. Buy https://wrong.example/item", {
            "required_numbers": [48],
            "required_links": ["https://shop.example/item"],
            "allowed_links": ["https://shop.example/item"],
        },
    )
    assert score["passed"] is False
    assert "wrong_or_missing_number:48" in score["failures"]
    assert "unapproved_link" in score["failures"]


def test_unlabelled_answer_is_not_reported_as_correct():
    assert quality.grade_answer_content("An arbitrary answer", {}) == {
        "graded": False, "passed": None, "failures": [],
    }


def test_multiturn_evaluation_preserves_state_and_grades_each_answer(monkeypatch, tmp_path):
    calls = []
    class Workflow:
        model = None
        def run(self, db, **kwargs):
            calls.append(kwargs)
            first = len(calls) == 1
            return SimpleNamespace(
                route="pricing", language="en", handoff=False, sources=[],
                answer="Which destination?" if first else "Japan costs HKD 48. https://shop.example/jp",
                awaiting_input="destination" if first else None,
                dialogue_state={"version": 1, "context": {"entities": {"product_type": "wifi"}}},
                model_diagnostics={"call_count": 0, "fallback_used": False},
            )
    monkeypatch.setattr(quality, "SupportAgentWorkflow", Workflow)
    suite = tmp_path / "cases.json"
    suite.write_text(json.dumps({"version": "multi", "cases": [{
        "id": "carryover", "category": "pricing", "query": "How much?",
        "expected_route": "pricing", "expected_language": "en", "expected_handoff": False,
        "turns": [
            {"content": "How much?", "expected_answer": {"required_phrases": ["destination"], "max_questions": 1}},
            {"content": "Japan", "expected_answer": {"required_numbers": [48], "required_links": ["https://shop.example/jp"]}},
        ],
    }]}), encoding="utf-8")
    report = quality.run_realistic_evaluation(None, 1, suite_path=suite)
    assert calls[1]["previous_dialogue_state"]["context"]["entities"]["product_type"] == "wifi"
    assert "Which destination?" in str(calls[1]["history"])
    assert report["metrics"]["answer_content_pass_pct"] == 100.0
    assert len(report["cases"][0]["turns"]) == 2
    assert report["cases"][0]["answer"].endswith("/jp")
def test_url_query_parameters_do_not_count_as_customer_questions():
    assert quality.grade_answer_content(
        "Purchase link: https://shop.example/plan?destination=jp&days=10",
        {"max_questions": 0},
    )["passed"] is True
