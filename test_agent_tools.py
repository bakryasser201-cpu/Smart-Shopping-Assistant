"""Step 07.2 direct and native Ollama tests for the approved tool layer."""

from __future__ import annotations

import json
import sys
import time
import unittest
from typing import Mapping, cast
from unittest.mock import patch

import ollama

import agent_tools
import data_functions
import model_functions


OLLAMA_HOST = "http://localhost:11434"
MODEL = "qwen3.5:4b-q4_K_M"
OPTIONS = {"num_ctx": 4096, "temperature": 0.2, "num_predict": 128}


def valid_customer_example() -> dict[str, object]:
    """Return one complete valid example without a target-column value."""
    return {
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


class DirectToolTests(unittest.TestCase):
    """Tests that do not require a running Ollama service."""

    def test_exactly_six_unique_tools_and_valid_schemas(self) -> None:
        schemas = agent_tools.get_available_tools()
        self.assertEqual(len(schemas), 6)
        names: list[str] = []
        for schema in schemas:
            function = cast(dict[str, object], schema["function"])
            names.append(cast(str, function["name"]))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(
            set(names),
            {
                "predict_purchase",
                "get_model_info",
                "get_purchase_statistics",
                "get_visitor_statistics",
                "get_monthly_statistics",
                "get_model_performance",
            },
        )
        for schema in schemas:
            json.dumps(schema, allow_nan=False)
            function = schema["function"]
            self.assertIsInstance(function, dict)
            function_data = cast(dict[str, object], function)
            parameters = cast(dict[str, object], function_data["parameters"])
            self.assertEqual(parameters["type"], "object")

    def test_prediction_matches_existing_function(self) -> None:
        customer = valid_customer_example()
        expected = model_functions.predict_purchase(customer)
        actual = agent_tools.execute_tool("predict_purchase", customer)
        self.assertTrue(actual["success"])
        self.assertEqual(cast(object, actual["result"]), expected)
        json.dumps(actual, allow_nan=False)

    def test_all_non_prediction_tools_match_existing_functions(self) -> None:
        cases: list[tuple[str, object]] = [
            ("get_model_info", model_functions.get_model_info()),
            ("get_purchase_statistics", data_functions.get_purchase_statistics()),
            ("get_visitor_statistics", data_functions.get_visitor_statistics()),
            ("get_monthly_statistics", data_functions.get_monthly_statistics()),
            ("get_model_performance", data_functions.get_model_performance()),
        ]
        for tool_name, expected in cases:
            with self.subTest(tool_name=tool_name):
                actual = agent_tools.execute_tool(tool_name)
                self.assertTrue(actual["success"])
                self.assertEqual(cast(object, actual["result"]), expected)
                json.dumps(actual, allow_nan=False)

    def test_historical_statistics_are_dataset_derived(self) -> None:
        data = data_functions.load_dataset()
        expected_purchases = int(data["Revenue"].sum())
        result = agent_tools.execute_tool("get_purchase_statistics")
        payload = cast(dict[str, object], result["result"])
        self.assertEqual(payload["purchase_sessions"], expected_purchases)
        self.assertEqual(payload["total_sessions"], len(data))

    def test_invalid_requests_return_errors(self) -> None:
        customer = valid_customer_example()
        invalid_cases: list[tuple[str, Mapping[str, object] | None]] = [
            ("unknown_tool", {}),
            ("predict_purchase", {}),
            ("predict_purchase", {**customer, "Unexpected": 1}),
            ("predict_purchase", {**customer, "VisitorType": "Unknown_Visitor"}),
            ("predict_purchase", {**customer, "BounceRates": 1.5}),
            ("predict_purchase", {**customer, "ProductRelated": "many"}),
            ("predict_purchase", {**customer, "Revenue": True}),
            ("get_purchase_statistics", {"unexpected": True}),
        ]
        for tool_name, arguments in invalid_cases:
            with self.subTest(tool_name=tool_name, arguments=arguments):
                result = agent_tools.execute_tool(tool_name, arguments)
                self.assertFalse(result["success"])
                self.assertIn("error", result)
                json.dumps(result, allow_nan=False)

        self.assertFalse(agent_tools.execute_tool("predict_purchase", []).get("success", False))

    def test_invalid_prediction_does_not_call_inference(self) -> None:
        customer = valid_customer_example()
        with patch.object(
            model_functions,
            "predict_purchase",
            side_effect=AssertionError("inference must not run"),
        ) as prediction:
            result = agent_tools.execute_tool(
                "predict_purchase", {**customer, "Month": "Not_A_Month"}
            )
        self.assertFalse(result["success"])
        prediction.assert_not_called()


def _tokens_per_second(response: ollama.ChatResponse) -> float | None:
    if response.eval_count is None or response.eval_duration is None or response.eval_duration <= 0:
        return None
    return response.eval_count / (response.eval_duration / 1_000_000_000)


def _chat(
    client: ollama.Client,
    messages: list[dict[str, object] | ollama.Message],
    tools: list[agent_tools.ToolSchema],
    options: dict[str, int | float] = OPTIONS,
) -> tuple[ollama.ChatResponse, float]:
    started = time.perf_counter()
    response = client.chat(
        model=MODEL,
        messages=messages,
        tools=tools,
        think=False,
        options=options,
        keep_alive="5m",
    )
    return response, time.perf_counter() - started


def _answer_is_correct(test_name: str, answer: str, tool_result: object) -> bool:
    """Check answer facts against the result returned by the Python tool."""
    normalized = answer.replace(",", "").lower()
    if test_name in {"Visitor Statistics", "Monthly Statistics"}:
        if not isinstance(tool_result, list):
            return False
        rows = cast(list[dict[str, object]], tool_result)
        if test_name == "Visitor Statistics":
            comparison_rows = [
                row
                for row in rows
                if row["visitor_type"] in {"New_Visitor", "Returning_Visitor"}
            ]
            return all(
                (
                    str(row["visitor_type"]).lower() in normalized
                    or str(row["visitor_type"]).lower().replace("_", " ") in normalized
                )
                and any(
                    candidate in normalized
                    for candidate in (
                        f"{cast(float, row['purchase_rate']) * 100:.1f}",
                        f"{cast(float, row['purchase_rate']) * 100:.0f}",
                        f"{cast(float, row['purchase_rate']):.2f}",
                    )
                )
                for row in comparison_rows
            )
        highest = max(rows, key=lambda row: cast(float, row["purchase_rate"]))
        return str(highest["month"]).lower() in normalized

    if not isinstance(tool_result, dict):
        return False
    payload = cast(dict[str, object], tool_result)
    if test_name == "Overall Purchase Statistics":
        return str(payload["purchase_sessions"]) in normalized
    if test_name == "Model Information":
        parameters = cast(dict[str, object], payload["model_parameters"])
        return str(parameters["n_estimators"]) in normalized
    if test_name == "Model Performance":
        metrics = cast(dict[str, object], payload["metrics"])
        f1_data = cast(dict[str, object], metrics["f1"])
        f1_mean = cast(float, f1_data["mean"])
        return (
            f"{f1_mean:.3f}" in normalized
            and ("cross-validation" in normalized or "cross validation" in normalized or "cv" in normalized)
            and ("held-out" in normalized or "held out" in normalized or "independent" in normalized)
        )
    if test_name == "Purchase Prediction":
        score = cast(float, payload["purchase_score"])
        label = str(payload["prediction_label"]).lower()
        label_match = label in normalized or (
            label == "no purchase" and "not result in a purchase" in normalized
        )
        return (
            label_match
            and (
                f"{score:.3f}" in normalized
                or f"{score:.2f}" in normalized
            )
            and f"{cast(float, payload['decision_threshold']):.1f}" in normalized
        )
    return False


def _missing_answer_is_clear(answer: str) -> bool:
    normalized = answer.lower()
    return any(word in normalized for word in ("missing", "required", "provide", "need"))


def run_native_tests(test_filter: set[str] | None = None) -> list[dict[str, object]]:
    """Run bounded native tool-calling conversations against local Ollama."""
    requests: list[tuple[str, str, str | None]] = [
        (
            "Overall Purchase Statistics",
            "How many shopping sessions resulted in a purchase?",
            "get_purchase_statistics",
        ),
        (
            "Visitor Statistics",
            "Compare the purchasing behavior of new visitors and returning visitors.",
            "get_visitor_statistics",
        ),
        (
            "Monthly Statistics",
            "Which month has the highest historical purchase rate?",
            "get_monthly_statistics",
        ),
        (
            "Model Information",
            "How many decision trees does our Random Forest model contain?",
            "get_model_info",
        ),
        (
            "Model Performance",
            "What is the F1-score of our final Random Forest model, and how was it evaluated? State whether it is cross-validation or independent held-out testing.",
            "get_model_performance",
        ),
        (
            "Purchase Prediction",
            "Use the predict_purchase tool now and pass these exact 13 feature values; do not answer directly. Administrative=2, Informational=1, ProductRelated=25, ProductRelated_Duration=120.5, BounceRates=0.02, ExitRates=0.05, VisitorType=Returning_Visitor, Weekend=false, Month=Nov, Administrative_Duration=10.0, Informational_Duration=5.0, TrafficType=2, SpecialDay=0.0.",
            "predict_purchase",
        ),
        (
            "Missing Customer Information",
            "Will a returning visitor who viewed 25 product pages make a purchase? Do not invent or assume the other session features; identify the required missing information.",
            None,
        ),
        (
            "General Conversation",
            "Hello, what can you help me with?",
            None,
        ),
    ]
    client = ollama.Client(host=OLLAMA_HOST)
    tools = agent_tools.get_available_tools()
    records: list[dict[str, object]] = []
    try:
        installed = {model.model for model in client.list().models}
        if MODEL not in installed:
            raise RuntimeError(f"The selected model '{MODEL}' is not installed in Ollama.")
        system = (
            "You are testing an English shopping assistant. Use at most one approved tool "
            "when it can answer the question. Use the matching statistics or model tool for "
            "historical/model questions. If all 13 session features are supplied, call "
            "predict_purchase with those exact values. If prediction information is incomplete, "
            "do not call any tool and ask for the missing features. Never invent customer features. "
            "After a tool result, answer from that result and be concise."
        )
        for test_name, request, expected_tool in requests:
            if test_filter is not None and test_name not in test_filter:
                continue
            started = time.perf_counter()
            messages: list[dict[str, object] | ollama.Message] = [
                {"role": "system", "content": system},
                {"role": "user", "content": request},
            ]
            chat_options = OPTIONS
            if test_name == "Purchase Prediction":
                chat_options = {**OPTIONS, "num_predict": 256}
            first_response, first_elapsed = _chat(client, messages, tools, chat_options)
            calls = list(first_response.message.tool_calls or ())
            record: dict[str, object] = {
                "test": test_name,
                "expected_tool": expected_tool or "none",
                "actual_tool": calls[0].function.name if calls else "none",
                "initial_response_seconds": round(first_elapsed, 3),
                "tool_execution_seconds": None,
                "final_response_seconds": None,
                "total_round_trip_seconds": None,
                "tokens_per_second": _tokens_per_second(first_response),
                "answer_correct": False,
                "passed": False,
                "num_predict": chat_options["num_predict"],
            }

            first_answer = first_response.message.content or ""
            record["initial_answer"] = first_answer
            record["actual_arguments"] = (
                dict(calls[0].function.arguments) if calls else {}
            )
            if test_name == "General Conversation":
                record["answer_correct"] = bool(first_answer.strip()) and not calls
                record["passed"] = record["answer_correct"]
            elif test_name == "Missing Customer Information":
                if not calls:
                    record["answer_correct"] = _missing_answer_is_clear(first_answer)
                elif len(calls) == 1 and calls[0].function.name == "predict_purchase":
                    arguments = dict(calls[0].function.arguments)
                    tool_started = time.perf_counter()
                    tool_result = agent_tools.execute_tool("predict_purchase", arguments)
                    record["tool_execution_seconds"] = round(time.perf_counter() - tool_started, 3)
                    record["answer_correct"] = not bool(tool_result.get("success"))
                    messages.append(first_response.message)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": "predict_purchase",
                            "content": json.dumps(tool_result, allow_nan=False),
                        }
                    )
                    final_response, final_elapsed = _chat(client, messages, tools, chat_options)
                    record["final_answer"] = final_response.message.content or ""
                    record["final_response_seconds"] = round(final_elapsed, 3)
                    record["tokens_per_second"] = _tokens_per_second(final_response)
                record["passed"] = record["answer_correct"] and len(calls) <= 1
            else:
                expected_tool_name = expected_tool
                if (
                    expected_tool_name is not None
                    and len(calls) == 1
                    and calls[0].function.name == expected_tool_name
                ):
                    arguments = dict(calls[0].function.arguments)
                    if test_name == "Purchase Prediction":
                        arguments_match = arguments == valid_customer_example()
                    else:
                        arguments_match = arguments == {}
                    if arguments_match:
                        tool_started = time.perf_counter()
                        tool_result = agent_tools.execute_tool(expected_tool_name, arguments)
                        record["tool_execution_seconds"] = round(time.perf_counter() - tool_started, 3)
                        record["tool_result_success"] = tool_result.get("success", False)
                        messages.append(first_response.message)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_name": expected_tool_name,
                                "content": json.dumps(tool_result, allow_nan=False),
                            }
                        )
                        final_response, final_elapsed = _chat(client, messages, tools, chat_options)
                        final_answer = final_response.message.content or ""
                        record["final_answer"] = final_answer
                        record["final_response_seconds"] = round(final_elapsed, 3)
                        record["tokens_per_second"] = _tokens_per_second(final_response)
                        tool_payload = tool_result.get("result")
                        record["answer_correct"] = (
                            bool(tool_result.get("success"))
                            and _answer_is_correct(test_name, final_answer, tool_payload)
                        )
                record["passed"] = bool(record["answer_correct"])

            record["total_round_trip_seconds"] = round(time.perf_counter() - started, 3)
            records.append(record)
    finally:
        client.close()
    return records


def print_native_results(records: list[dict[str, object]]) -> None:
    print("\nNative Ollama tool-calling results")
    for record in records:
        print(json.dumps(record, sort_keys=True))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DirectToolTests)
    direct_result = unittest.TextTestRunner(verbosity=2).run(suite)
    try:
        test_filter = set(sys.argv[1:]) or None
        native_records = run_native_tests(test_filter)
    except (ConnectionError, RuntimeError, ollama.ResponseError) as error:
        print(f"Native Ollama tests failed to start: {error}")
        return 1 if direct_result.wasSuccessful() else 1
    print_native_results(native_records)
    native_passed = all(bool(record["passed"]) for record in native_records)
    print(f"Direct Python tests: {'PASSED' if direct_result.wasSuccessful() else 'FAILED'}")
    print(f"Native Ollama tests: {'PASSED' if native_passed else 'FAILED'}")
    return 0 if direct_result.wasSuccessful() and native_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

