"""Step 09 integration tests across the saved model, tools, agent, and data layer."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import agent_tools
import data_functions
import model_functions
from agent import ShoppingAssistant
from test_agent import CUSTOMER_TEXT, FakeClient


VALID_CUSTOMER: dict[str, object] = {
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


class IntegrationTests(unittest.TestCase):
    """Essential cross-layer checks for the Step 09 integration boundary."""

    def test_prediction_matches_direct_tool_and_agent(self) -> None:
        direct_result = model_functions.predict_purchase(VALID_CUSTOMER)
        tool_result = agent_tools.execute_tool("predict_purchase", VALID_CUSTOMER)
        self.assertTrue(tool_result.get("success"))
        self.assertEqual(tool_result.get("result"), direct_result)

        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        response = assistant.chat(CUSTOMER_TEXT)
        self.assertIn(direct_result["prediction_label"], response)
        self.assertIn(f"{direct_result['purchase_score']:.3f}", response)
        self.assertEqual(client.calls, [])
        self.assertEqual(assistant.last_timings["execution_path"], "deterministic")

    def test_dashboard_sources_match_dataset_and_saved_configuration(self) -> None:
        data = data_functions.load_dataset()
        statistics = data_functions.get_purchase_statistics()
        self.assertEqual(statistics["total_sessions"], len(data))
        self.assertEqual(statistics["purchase_sessions"], int(data["Revenue"].sum()))
        self.assertEqual(
            statistics["no_purchase_sessions"],
            len(data) - int(data["Revenue"].sum()),
        )

        config = model_functions.load_model_config()
        self.assertEqual(config["algorithm"], "RandomForestClassifier")
        self.assertEqual(len(config["selected_features"]), 13)
        self.assertEqual(config["decision_threshold"], 0.5)
        performance = data_functions.get_model_performance()
        self.assertEqual(
            performance["evaluation_protocol"],
            "saved-training-partition development cross-validation",
        )
        self.assertFalse(performance["independent_held_out_test_evaluated_here"])

    def test_feature_questions_use_tool_backed_deterministic_routing(self) -> None:
        selected_features = model_functions.load_model_config()["selected_features"]
        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        response = assistant.chat("Tell me 3 features from our 13 features.")
        self.assertEqual(assistant.last_timings["execution_path"], "deterministic")
        self.assertEqual(assistant.last_timings["llm_response_count"], 0)
        self.assertEqual(assistant.last_timings["tool_names"], ["get_model_info"])
        self.assertEqual(client.calls, [])
        self.assertEqual(sum(feature in response for feature in selected_features), 3)

        all_features_response = assistant.chat("List all 13 features used by the model.")
        self.assertEqual(sum(feature in all_features_response for feature in selected_features), 13)

    def test_invalid_feature_counts_are_rejected_without_llm(self) -> None:
        for question in ("Tell me 0 features.", "List 14 features from the model."):
            client = FakeClient()
            assistant = ShoppingAssistant(client=client)
            response = assistant.chat(question)
            self.assertIn("between 1 and 13", response)
            self.assertEqual(assistant.last_timings["execution_path"], "deterministic")
            self.assertEqual(client.calls, [])

    def test_explanatory_feature_question_stays_native(self) -> None:
        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        response = assistant.chat("Explain why these features may be useful for prediction.")
        self.assertEqual(response, "Mocked response.")
        self.assertEqual(assistant.last_timings["execution_path"], "native_qwen")
        self.assertEqual(len(client.calls), 1)

    def test_customer_state_isolated_and_reset(self) -> None:
        first = ShoppingAssistant(client=FakeClient())
        second = ShoppingAssistant(client=FakeClient())
        first.chat("Administrative=2")
        self.assertEqual(first.customer_features, {"Administrative": 2})
        self.assertEqual(second.customer_features, {})
        first.reset_conversation()
        self.assertEqual(first.customer_features, {})
        self.assertEqual(first.conversation_history, [])

    def test_invalid_prediction_inputs_never_reach_inference(self) -> None:
        invalid_inputs: list[dict[str, object]] = [
            {key: value for key, value in VALID_CUSTOMER.items() if key != "SpecialDay"},
            {**VALID_CUSTOMER, "Unexpected": 1},
            {**VALID_CUSTOMER, "VisitorType": "Unknown"},
            {**VALID_CUSTOMER, "BounceRates": 2.0},
            {**VALID_CUSTOMER, "ProductRelated": -1},
            {**VALID_CUSTOMER, "Administrative": float("nan")},
            {**VALID_CUSTOMER, "Revenue": True},
        ]
        with patch.object(model_functions, "predict_purchase", side_effect=AssertionError("inference called")):
            for customer_data in invalid_inputs:
                result = agent_tools.execute_tool("predict_purchase", customer_data)
                self.assertFalse(result.get("success"))

    def test_controlled_ollama_failure_is_reported(self) -> None:
        client = FakeClient(error=TimeoutError("controlled timeout"))
        assistant = ShoppingAssistant(client=client)
        response = assistant.chat("Compare visitor types and explain the historical difference.")
        self.assertIn("could not reach the local shopping assistant service", response.lower())
        self.assertEqual(assistant.last_timings["execution_path"], "native_qwen_error")

    def test_prediction_can_be_completed_across_multiple_messages(self) -> None:
        client = FakeClient()
        assistant = ShoppingAssistant(client=client)
        partial = ", ".join(
            f"{feature}={value}"
            for feature, value in VALID_CUSTOMER.items()
            if feature != "SpecialDay"
        )
        assistant.chat(partial)
        calls_after_partial = len(client.calls)
        response = assistant.chat("SpecialDay=0.0. Will this customer make a purchase?")
        expected = model_functions.predict_purchase(VALID_CUSTOMER)
        self.assertIn(expected["prediction_label"], response)
        self.assertEqual(len(client.calls), calls_after_partial)
        self.assertEqual(assistant.last_timings["execution_path"], "deterministic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
