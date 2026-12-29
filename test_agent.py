"""Step 07.4 deterministic and essential native tests for agent.py."""

from __future__ import annotations

import argparse
import json
import time
import unittest
from typing import Callable, Mapping, Sequence, cast

import ollama

import agent_tools
import data_functions
import model_functions
from agent import MODEL, ShoppingAssistant


CUSTOMER_TEXT = (
    "Use the predict_purchase tool for this complete session: "
    "Administrative=2, Informational=1, ProductRelated=25, "
    "ProductRelated_Duration=120.5, BounceRates=0.02, ExitRates=0.05, "
    "VisitorType=Returning_Visitor, Weekend=false, Month=Nov, "
    "Administrative_Duration=10.0, Informational_Duration=5.0, "
    "TrafficType=2, SpecialDay=0.0."
)


def _assistant_response(content: str) -> ollama.ChatResponse:
    return ollama.ChatResponse(message=ollama.Message(role="assistant", content=content))


def _tool_response(tool_name: str, arguments: dict[str, object] | None = None) -> ollama.ChatResponse:
    function = ollama.Message.ToolCall.Function(
        name=tool_name,
        arguments=arguments or {},
    )
    tool_call = ollama.Message.ToolCall(function=function)
    return ollama.ChatResponse(
        message=ollama.Message(role="assistant", tool_calls=[tool_call])
    )


class FakeClient:
    """Controlled client for deterministic tests; it never contacts Ollama."""

    def __init__(
        self,
        responses: list[ollama.ChatResponse] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[dict[str, object]] = []

    def chat(
        self,
        model: str = "",
        messages: Sequence[Mapping[str, object] | ollama.Message] | None = None,
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        think: bool | str | None = None,
        options: Mapping[str, int | float] | None = None,
        keep_alive: float | str | None = None,
    ) -> ollama.ChatResponse:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "think": think,
                "options": options,
                "keep_alive": keep_alive,
            }
        )
        if self.error is not None:
            raise self.error
        if self.responses:
            return self.responses.pop(0)
        return _assistant_response("Mocked response.")

    def close(self) -> None:
        return None

    def list(self) -> ollama.ListResponse:
        return ollama.ListResponse(models=[])


class DirectAgentTests(unittest.TestCase):
    """Fast tests using real approved Python tools and controlled clients."""

    def test_simple_statistics_use_deterministic_routing_and_real_data(self) -> None:
        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        answer = assistant.chat("How many shopping sessions resulted in a purchase?")
        expected = data_functions.get_purchase_statistics()["purchase_sessions"]
        self.assertIn(f"{expected:,}", answer)
        self.assertEqual(assistant.last_timings["execution_path"], "deterministic")
        self.assertEqual(assistant.last_timings["llm_response_count"], 0)
        self.assertEqual(client.calls, [])

    def test_complete_prediction_uses_real_tool_result_without_llm(self) -> None:
        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        expected = model_functions.predict_purchase(
            {
                "Administrative": 2,
                "Informational": 1,
                "ProductRelated": 25,
                "ProductRelated_Duration": 120.5,
                "BounceRates": 0.02,
                "ExitRates": 0.05,
                "VisitorType": "Returning_Visitor",
                "Weekend": False,
                "Month": "Nov",
                "Administrative_Duration": 10.0,
                "Informational_Duration": 5.0,
                "TrafficType": 2,
                "SpecialDay": 0.0,
            }
        )
        answer = assistant.chat(CUSTOMER_TEXT)
        self.assertIn(expected["prediction_label"], answer)
        self.assertIn(f"{expected['purchase_score']:.3f}", answer)
        self.assertEqual(assistant.last_timings["execution_path"], "deterministic")
        self.assertEqual(client.calls, [])

    def test_incomplete_prediction_blocks_inference(self) -> None:
        client = FakeClient(error=AssertionError("LLM must not be called"))
        assistant = ShoppingAssistant(client=client)
        answer = assistant.chat("Will a returning visitor who viewed 25 product pages make a purchase?")
        self.assertIn("missing", answer.lower())
        self.assertFalse(assistant.last_timings["used_llm"])
        self.assertEqual(client.calls, [])

    def test_collection_correction_and_invalid_correction_block(self) -> None:
        assistant = ShoppingAssistant(client=FakeClient())
        assistant.chat("Administrative=2, Month=Nov")
        self.assertEqual(assistant.customer_features["Administrative"], 2)
        assistant.chat("Administrative to 3")
        self.assertEqual(assistant.customer_features["Administrative"], 3)
        assistant.chat("Administrative=invalid")
        self.assertEqual(assistant.customer_features["Administrative"], 3)
        answer = assistant.chat("Will this customer make a purchase?")
        self.assertIn("invalid", answer.lower())
        self.assertFalse(assistant.last_timings["used_llm"])

    def test_ambiguous_and_negated_values_are_not_accepted(self) -> None:
        ambiguous = ShoppingAssistant(client=FakeClient())
        ambiguous.chat("Administrative=2 or 3")
        self.assertNotIn("Administrative", ambiguous.customer_features)
        negated = ShoppingAssistant(client=FakeClient())
        negated.chat("Do not use Administrative=2 as customer information.")
        self.assertNotIn("Administrative", negated.customer_features)

    def test_methodology_question_does_not_trigger_prediction_gate(self) -> None:
        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        for question in (
            "How does the purchase prediction methodology work?",
            "What is the prediction threshold?",
        ):
            answer = assistant.chat(question)
            self.assertEqual(answer, "Mocked response.")
            self.assertEqual(assistant.last_timings["execution_path"], "native_qwen")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(assistant.customer_features, {})

    def test_new_customer_reset_and_instance_isolation(self) -> None:
        first = ShoppingAssistant(client=FakeClient())
        first.chat("Administrative=2")
        first.chat("new customer")
        self.assertEqual(first.customer_features, {})
        first.chat("Administrative=4")
        second = ShoppingAssistant(client=FakeClient())
        self.assertEqual(second.customer_features, {})
        first.reset_conversation()
        self.assertEqual(first.customer_features, {})
        self.assertEqual(first.conversation_history, [])

    def test_memory_boundaries_preserve_complete_turns(self) -> None:
        assistant = ShoppingAssistant(client=FakeClient())
        for _ in range(12):
            assistant.chat("hello")
        history = assistant.conversation_history
        self.assertLessEqual(len(history), 18)
        self.assertIsInstance(history[0], dict)
        first_message = cast(dict[str, object], history[0])
        self.assertEqual(first_message["role"], "user")
        self.assertEqual(len(history) % 2, 0)

    def test_native_message_ordering_and_tool_result_pairing_with_mock(self) -> None:
        client = FakeClient(
            responses=[
                _tool_response("get_visitor_statistics"),
                _assistant_response("New visitors have the higher historical rate."),
            ]
        )
        assistant = ShoppingAssistant(client=client)
        assistant.chat("Compare new and returning visitors in a detailed analysis.")
        history = assistant.conversation_history
        self.assertEqual([message["role"] if isinstance(message, dict) else message.role for message in history], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(assistant.last_timings["execution_path"], "native_qwen")

    def test_unknown_tool_and_round_limit_are_safe(self) -> None:
        unknown_client = FakeClient(
            responses=[
                _tool_response("not_approved"),
                _assistant_response("The requested tool was not approved."),
            ]
        )
        unknown = ShoppingAssistant(client=unknown_client)
        unknown.chat("Compare visitors in a detailed analysis.")
        tool_messages = [message for message in unknown.conversation_history if isinstance(message, dict) and message.get("role") == "tool"]
        self.assertTrue(tool_messages)
        self.assertIn('"success": false', cast(str, tool_messages[0]["content"]))

        repeated_client = FakeClient(
            responses=[_tool_response("not_approved"), _tool_response("not_approved"), _tool_response("not_approved")]
        )
        repeated = ShoppingAssistant(client=repeated_client)
        answer = repeated.chat("Give me a complex comparison of visitor behavior.")
        self.assertIn("limit", answer.lower())

    def test_connection_error_is_not_reported_as_success(self) -> None:
        assistant = ShoppingAssistant(client=FakeClient(error=TimeoutError("timeout")))
        answer = assistant.chat("Compare visitors in a detailed analysis.")
        self.assertIn("could not reach", answer.lower())
        self.assertEqual(assistant.last_timings["execution_path"], "native_qwen_error")

    def test_stable_cache_reuses_success_and_keeps_predictions_uncached(self) -> None:
        assistant = ShoppingAssistant(client=FakeClient())
        assistant.chat("How many shopping sessions resulted in a purchase?")
        self.assertFalse(assistant.last_timings["cache_hit"])
        first = assistant.chat("How many shopping sessions resulted in a purchase?")
        self.assertTrue(assistant.last_timings["cache_hit"])
        self.assertIn("1,908", first)


def run_native_tests() -> list[dict[str, object]]:
    """Run one small representative native suite against the real local model."""
    records: list[dict[str, object]] = []

    def record(name: str, action: Callable[[ShoppingAssistant], str], expected: Callable[[str, ShoppingAssistant], bool]) -> None:
        assistant = ShoppingAssistant()
        started = time.perf_counter()
        try:
            assistant.verify_connection()
            answer = action(assistant)
            elapsed = time.perf_counter() - started
            passed = expected(answer, assistant)
            records.append(
                {
                    "test": name,
                    "answer": answer,
                    "seconds": round(elapsed, 3),
                    "passed": passed,
                    "timings": dict(assistant.last_timings),
                }
            )
        except Exception as error:
            records.append({"test": name, "seconds": round(time.perf_counter() - started, 3), "passed": False, "error": str(error)})
        finally:
            assistant.close()

    record(
        "Simple historical statistics fast path",
        lambda assistant: assistant.chat("How many shopping sessions resulted in a purchase?"),
        lambda answer, assistant: "1,908" in answer and assistant.last_timings.get("execution_path") == "deterministic",
    )

    follow_up = ShoppingAssistant()
    started = time.perf_counter()
    try:
        follow_up.verify_connection()
        first = follow_up.chat("How many shopping sessions resulted in a purchase?")
        answer = follow_up.chat("Based on the historical result above, what does that rate mean for an individual session?")
        passed = "15.47" in answer or "historical" in answer.lower()
        records.append({"test": "Follow-up using conversation context", "answer": answer, "first_answer": first, "seconds": round(time.perf_counter() - started, 3), "passed": passed, "timings": dict(follow_up.last_timings)})
    except Exception as error:
        records.append({"test": "Follow-up using conversation context", "seconds": round(time.perf_counter() - started, 3), "passed": False, "error": str(error)})
    finally:
        follow_up.close()

    record(
        "Complete purchase prediction fast path",
        lambda assistant: assistant.chat(CUSTOMER_TEXT),
        lambda answer, assistant: "uncalibrated" in answer.lower() and assistant.last_timings.get("execution_path") == "deterministic",
    )
    record(
        "Incomplete prediction validation path",
        lambda assistant: assistant.chat("Will a returning visitor who viewed 25 product pages make a purchase?"),
        lambda answer, assistant: "missing" in answer.lower() and assistant.last_timings.get("used_llm") is False,
    )
    record(
        "Complex analytical native tool call",
        lambda assistant: assistant.chat("Compare the historical purchase rates of new and returning visitors and explain which is higher."),
        lambda answer, assistant: assistant.last_timings.get("tool_names") == ["get_visitor_statistics"]
        and "24.9" in answer
        and "13.9" in answer,
    )
    return records


def _run_direct() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DirectAgentTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def _run_native() -> bool:
    records = run_native_tests()
    print("\nNative Step 07.4 results")
    for record in records:
        print(json.dumps(record, sort_keys=True, default=str))
    return all(bool(record.get("passed")) for record in records)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test the Smart Shopping Assistant agent.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--direct", action="store_true", help="Run fast deterministic and mocked-client tests.")
    group.add_argument("--native", action="store_true", help="Run the small real Ollama smoke suite.")
    group.add_argument("--all", action="store_true", help="Run direct tests followed by native tests.")
    args = parser.parse_args()

    if args.native:
        return 0 if _run_native() else 1
    if args.all:
        direct_passed = _run_direct()
        native_passed = _run_native()
        return 0 if direct_passed and native_passed else 1
    return 0 if _run_direct() else 1


if __name__ == "__main__":
    raise SystemExit(main())

