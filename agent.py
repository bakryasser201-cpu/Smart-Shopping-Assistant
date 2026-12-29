"""Step 07.3 conversational Smart Shopping Assistant."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Mapping, Protocol, Sequence, cast

import ollama

import agent_tools
import data_functions
import model_functions


OLLAMA_HOST = "http://localhost:11434"
MODEL = "qwen3.5:4b-q4_K_M"
KEEP_ALIVE = "15m"
MAX_TOOL_ROUNDS = 2
MAX_HISTORY_MESSAGES = 18
TURN_BUDGET_SECONDS = 150.0
SHORT_OPTIONS = {"num_ctx": 4096, "temperature": 0.2, "num_predict": 128}
PREDICTION_OPTIONS = {"num_ctx": 4096, "temperature": 0.2, "num_predict": 256}


SYSTEM_PROMPT = """You are the Smart Shopping Assistant for this university project.
Answer in English only. Use the approved tools for historical shopping statistics,
model information, model performance, and complete purchase predictions. Never
invent project statistics, model metrics, or customer feature values. Ask for
missing or invalid prediction inputs. Historical purchase rates describe the
dataset; they are not individual predictions. Describe purchase_score as an
uncalibrated model score, not a guaranteed probability. The model-performance
tool reports development cross-validation results, not independent held-out test
performance. Politely handle unrelated requests without using tools unnecessarily.
Use predict_purchase only with the exact deterministic customer state supplied
below; do not add, infer, or silently default any feature."""


PREDICTION_FEATURES = tuple(agent_tools.PREDICTION_FEATURES)
ChatMessage = dict[str, object] | ollama.Message


class OllamaClientProtocol(Protocol):
    """Small common client surface used by the real and controlled clients."""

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
        ...

    def list(self) -> ollama.ListResponse:
        ...

    def close(self) -> None:
        ...


def _schema_properties() -> dict[str, dict[str, object]]:
    function = cast(dict[str, object], agent_tools.PREDICTION_SCHEMA["function"])
    parameters = cast(dict[str, object], function["parameters"])
    return cast(dict[str, dict[str, object]], parameters["properties"])


def _clean_token(token: str) -> str:
    return token.strip().strip(".,;!?)]}")


def _convert_token(token: str) -> object:
    cleaned = _clean_token(token)
    lowered = cleaned.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if re.fullmatch(r"[-+]?\d+", cleaned):
        return int(cleaned)
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", cleaned):
        return float(cleaned)
    return cleaned


def _validate_schema_value(feature: str, value: object) -> None:
    """Validate one explicit value using the existing native tool schema."""
    properties = _schema_properties()
    property_schema = properties[feature]
    expected_type = property_schema["type"]
    allowed_types = [expected_type] if isinstance(expected_type, str) else expected_type
    if not isinstance(allowed_types, list):
        raise ValueError(f"{feature} has an invalid schema type.")

    valid_type = False
    if "boolean" in allowed_types and isinstance(value, bool):
        valid_type = True
    if "integer" in allowed_types and isinstance(value, int) and not isinstance(value, bool):
        valid_type = True
    if "number" in allowed_types and isinstance(value, (int, float)) and not isinstance(value, bool):
        valid_type = math.isfinite(float(value))
    if "string" in allowed_types and isinstance(value, str):
        valid_type = True
    if not valid_type:
        raise ValueError(f"{feature} has an invalid value type.")

    enum = property_schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        raise ValueError(f"{feature} must be one of {enum}.")
    minimum = property_schema.get("minimum")
    maximum = property_schema.get("maximum")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if isinstance(minimum, (int, float)) and number < minimum:
            raise ValueError(f"{feature} must be at least {minimum}.")
        if isinstance(maximum, (int, float)) and number > maximum:
            raise ValueError(f"{feature} must be at most {maximum}.")


def _required_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} was not an object.")
    return value


def _required_text(data: Mapping[str, object], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{context} did not contain text field {key!r}.")
    return value


def _required_integer(data: Mapping[str, object], key: str, context: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{context} did not contain integer field {key!r}.")
    return value


def _required_number(data: Mapping[str, object], key: str, context: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} did not contain numeric field {key!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{context} contained a non-finite field {key!r}.")
    return number


def _extract_customer_values(text: str) -> tuple[dict[str, object], dict[str, str]]:
    """Extract clear values and report ambiguous or untrusted feature mentions."""
    values: dict[str, object] = {}
    errors: dict[str, str] = {}
    token = rf"[^\s,;]+"
    for feature in sorted(PREDICTION_FEATURES, key=len, reverse=True):
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(feature)}\s*(?:=|:|\bis\b|\bto\b)\s*({token})",
            re.IGNORECASE,
        )
        matches = list(pattern.finditer(text))
        if matches:
            feature_values = [_convert_token(match.group(1)) for match in matches]
            prefix = text[max(0, matches[-1].start() - 32) : matches[-1].start()].lower()
            suffix = text[matches[-1].end() : matches[-1].end() + 20].lower()
            if re.search(r"\b(?:not|don't|do not|without|never|no)\b", prefix):
                errors[feature] = "The feature value was negated and was not accepted."
            elif re.search(r"\bexample\b", prefix) or "e.g." in prefix:
                errors[feature] = "Example values are not treated as customer information."
            elif "or" in suffix.split()[:3]:
                errors[feature] = "The feature value is ambiguous; provide one explicit value."
            elif len({repr(value) for value in feature_values}) > 1:
                errors[feature] = "Contradictory values were supplied in one message."
            else:
                values[feature] = feature_values[-1]
        malformed = re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(feature)}\s*(?:=|:|\bis\b|\bto\b)\s*(?:,|;|$)",
            text,
            re.IGNORECASE,
        )
        if malformed:
            errors[feature] = "A value is required after the feature name."

    lower = text.lower()
    prediction_context = any(
        word in lower for word in ("predict", "prediction", "customer", "shopping session")
    )
    if prediction_context:
        product_pages = re.search(r"\b(\d+)\s+product(?:[- ]related)?\s+pages?\b", lower)
        if product_pages and "ProductRelated" not in values:
            values["ProductRelated"] = int(product_pages.group(1))
        if re.search(r"\breturning\s+visitor\b", lower) and "VisitorType" not in values:
            values["VisitorType"] = "Returning_Visitor"
        elif re.search(r"\bnew\s+visitor\b", lower) and "VisitorType" not in values:
            values["VisitorType"] = "New_Visitor"
        elif re.search(r"\bother\s+visitor\b", lower) and "VisitorType" not in values:
            values["VisitorType"] = "Other"
    return values, errors


def _is_new_customer_request(text: str) -> bool:
    return re.search(
        r"\b(?:new customer|different customer|new shopping session|start over with a new customer)\b",
        text.lower(),
    ) is not None


def _is_prediction_request(text: str) -> bool:
    lower = text.lower()
    methodology = any(
        phrase in lower
        for phrase in (
            "how does",
            "how is",
            "what is the purpose",
            "which features",
            "explain the model",
            "prediction methodology",
            "prediction threshold",
            "what is a prediction",
        )
    )
    if "prediction" in lower and any(
        phrase in lower for phrase in ("prediction score", "decision threshold", "model performance")
    ) and not re.search(r"\b(?:this|the)\s+(?:customer|session)\b", lower):
        methodology = True
    if methodology and not re.search(r"\b(?:this|the)\s+(?:customer|session)\b", lower):
        return False
    if _requires_reasoning(text) and not re.search(r"\b(?:this|the)\s+(?:customer|session)\b", lower):
        return False
    if "predict" in lower or "prediction" in lower:
        return True
    return re.search(r"\b(?:will|would|can|could)\b.*\bpurchase\b", lower) is not None


def _is_simple_greeting(text: str) -> bool:
    return text.strip().lower() in {
        "hello",
        "hi",
        "hey",
        "hello there",
        "good morning",
        "good afternoon",
        "good evening",
    }


def _requires_reasoning(text: str) -> bool:
    lower = text.lower()
    return any(
        phrase in lower
        for phrase in ("compare", "why", "explain", "interpret", "analyze", "analyse", "trend")
    )


def _direct_model_info_request(text: str) -> tuple[str, int | None] | None:
    """Classify concise factual model questions for deterministic routing."""
    lower = text.lower()
    if _requires_reasoning(text):
        return None

    count_match = re.search(r"(?<!\w)([-+]?\d+)\s+features?\b", lower)
    requested_count = int(count_match.group(1)) if count_match else None
    asks_feature_list = (
        "feature" in lower
        and any(
            phrase in lower
            for phrase in (
                "tell me",
                "list",
                "show me",
                "what features does",
                "what features do",
                "which features does",
                "which features do",
                "features used",
            )
        )
    )
    if asks_feature_list and not any(
        phrase in lower for phrase in ("how many", "number of", "count of")
    ):
        return "feature_list", requested_count
    if "feature" in lower and any(
        phrase in lower for phrase in ("how many", "number of", "count of")
    ):
        return "feature_count", None
    if "decision threshold" in lower or "threshold" in lower and "model" in lower:
        return "threshold", None
    if "decision tree" in lower or "decision trees" in lower or "n_estimators" in lower:
        return "trees", None
    if "model configuration" in lower:
        return "configuration", None
    if any(
        phrase in lower
        for phrase in (
            "what model",
            "which model",
            "model name",
            "what algorithm",
            "which algorithm",
        )
    ):
        return "model", None
    return None


class ShoppingAssistant:
    """A bounded, session-only conversational agent backed by local Ollama."""

    def __init__(
        self,
        *,
        host: str = OLLAMA_HOST,
        model: str = MODEL,
        client: OllamaClientProtocol | None = None,
    ) -> None:
        self.host = host
        self.model = model
        self.client: OllamaClientProtocol = client or ollama.Client(host=host, timeout=120.0)
        self._owns_client = client is None
        self._history: list[ChatMessage] = []
        self._customer_features: dict[str, object] = {}
        self._turn_input_errors: list[str] = []
        self._unresolved_feature_errors: dict[str, str] = {}
        self._stable_cache: dict[
            str, tuple[tuple[tuple[str, int, int], ...], agent_tools.ToolResult]
        ] = {}
        self.last_timings: dict[str, object] = {}

    @property
    def conversation_history(self) -> list[ChatMessage]:
        """Return a copy of the bounded in-memory conversation history."""
        return list(self._history)

    @property
    def customer_features(self) -> dict[str, object]:
        """Return the explicitly supplied customer feature state."""
        return dict(self._customer_features)

    @property
    def missing_customer_features(self) -> list[str]:
        return [feature for feature in PREDICTION_FEATURES if feature not in self._customer_features]

    def verify_connection(self) -> None:
        """Verify that Ollama is reachable and the configured model is installed."""
        installed_models: set[str] = set()
        for model in self.client.list().models:
            if model.model is not None:
                installed_models.add(model.model)
        if self.model not in installed_models:
            raise RuntimeError(f"The selected model '{self.model}' is not installed in Ollama.")

    def reset_conversation(self) -> None:
        """Clear conversation messages and the current customer's feature state."""
        self._history.clear()
        self._customer_features.clear()
        self._turn_input_errors.clear()
        self._unresolved_feature_errors.clear()
        self._stable_cache.clear()
        self.last_timings = {}

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _update_customer_state(self, user_message: str) -> None:
        self._turn_input_errors = []
        if _is_new_customer_request(user_message):
            self._customer_features.clear()
            self._unresolved_feature_errors.clear()

        extracted_values, extracted_errors = _extract_customer_values(user_message)
        for feature, error in extracted_errors.items():
            self._unresolved_feature_errors[feature] = error
            self._turn_input_errors.append(f"{feature}: {error}")

        for feature, value in extracted_values.items():
            try:
                _validate_schema_value(feature, value)
            except ValueError as error:
                self._unresolved_feature_errors[feature] = str(error)
                self._turn_input_errors.append(f"{feature}: {error}")
                continue
            self._customer_features[feature] = value
            self._unresolved_feature_errors.pop(feature, None)

        if not self.missing_customer_features and not self._unresolved_feature_errors:
            try:
                model_functions.validate_input(self._customer_features)
            except (TypeError, ValueError) as error:
                self._turn_input_errors.append(str(error))

        for feature, error in self._unresolved_feature_errors.items():
            detail = f"{feature}: {error}"
            if detail not in self._turn_input_errors:
                self._turn_input_errors.append(detail)

    def _state_context(self) -> str:
        supplied = json.dumps(self._customer_features, sort_keys=True)
        missing = ", ".join(self.missing_customer_features) or "none"
        errors = "; ".join(self._turn_input_errors) or "none"
        return (
            "Deterministic session state, derived only from explicit user messages:\n"
            f"Supplied customer features: {supplied}\n"
            f"Missing customer features: {missing}\n"
            f"Current input validation errors: {errors}\n"
            "For predict_purchase, arguments must exactly equal the supplied state, "
            "and every feature must be present and valid."
        )

    def _system_message(self) -> dict[str, object]:
        if self._customer_features or self._turn_input_errors or self._unresolved_feature_errors:
            content = f"{SYSTEM_PROMPT}\n\n{self._state_context()}"
        else:
            content = SYSTEM_PROMPT
        return {"role": "system", "content": content}

    def _messages_for_model(self) -> list[ChatMessage]:
        return [self._system_message(), *self._history]

    def _trim_history(self) -> None:
        """Remove complete oldest user turns, never an isolated tool message."""
        while len(self._history) > MAX_HISTORY_MESSAGES:
            user_positions = [
                index
                for index, message in enumerate(self._history)
                if self._message_role(message) == "user"
            ]
            if len(user_positions) < 2:
                return
            del self._history[: user_positions[1]]

    @staticmethod
    def _message_role(message: ChatMessage) -> str:
        if isinstance(message, ollama.Message):
            return message.role
        return str(message.get("role", ""))

    @staticmethod
    def _tool_error(tool_name: str, error_type: str, message: str) -> agent_tools.ToolResult:
        return {
            "success": False,
            "tool_name": tool_name,
            "error": {"type": error_type, "message": message},
        }

    def _validate_prediction_call(self, arguments: object) -> agent_tools.ToolResult | None:
        if self._turn_input_errors:
            return self._tool_error(
                "predict_purchase",
                "customer_input_error",
                "; ".join(self._turn_input_errors),
            )
        if self.missing_customer_features:
            return self._tool_error(
                "predict_purchase",
                "missing_customer_features",
                f"Missing required features: {self.missing_customer_features}",
            )
        if not isinstance(arguments, Mapping):
            return self._tool_error(
                "predict_purchase", "invalid_arguments", "Prediction arguments must be a JSON object."
            )
        normalized = dict(arguments)
        if normalized != self._customer_features:
            return self._tool_error(
                "predict_purchase",
                "unconfirmed_customer_features",
                "Prediction arguments must exactly match customer values explicitly supplied by the user.",
            )
        try:
            model_functions.validate_input(normalized)
        except (TypeError, ValueError) as error:
            return self._tool_error("predict_purchase", "validation_error", str(error))
        return None

    def _execute_requested_tool(
        self,
        tool_name: str,
        arguments: object,
        cache: dict[str, agent_tools.ToolResult],
    ) -> agent_tools.ToolResult:
        if tool_name == "predict_purchase":
            validation_error = self._validate_prediction_call(arguments)
            if validation_error is not None:
                return validation_error

        try:
            cache_key = json.dumps(
                {"tool": tool_name, "arguments": arguments},
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError):
            cache_key = repr((tool_name, arguments))
        if cache_key in cache:
            return cache[cache_key]

        if tool_name != "predict_purchase" and arguments == {}:
            result, _ = self._cached_tool_result(tool_name)
        else:
            result = agent_tools.execute_tool(tool_name, arguments)
        cache[cache_key] = result
        return result

    @staticmethod
    def _response_metadata(response: ollama.ChatResponse) -> dict[str, object]:
        metadata: dict[str, object] = {}
        load_duration = response.load_duration
        prompt_eval_duration = response.prompt_eval_duration
        prompt_eval_count = response.prompt_eval_count
        eval_duration = response.eval_duration
        eval_count = response.eval_count
        total_duration = response.total_duration
        fields: tuple[tuple[str, int | None], ...] = (
            ("load_duration", load_duration),
            ("prompt_eval_duration", prompt_eval_duration),
            ("prompt_eval_count", prompt_eval_count),
            ("eval_duration", eval_duration),
            ("eval_count", eval_count),
            ("total_duration", total_duration),
        )
        for field, value in fields:
            if value is not None:
                metadata[field] = value
        if load_duration is not None:
            metadata["load_duration_seconds"] = load_duration / 1_000_000_000
        if prompt_eval_duration is not None:
            metadata["prompt_eval_duration_seconds"] = prompt_eval_duration / 1_000_000_000
        if eval_duration is not None:
            metadata["eval_duration_seconds"] = eval_duration / 1_000_000_000
        if eval_count is not None and eval_duration is not None and eval_duration > 0:
            metadata["tokens_per_second"] = eval_count / (eval_duration / 1_000_000_000)
        return metadata

    def _safe_response_text(self, content: str | None) -> str:
        if content and content.strip():
            return content.strip()
        return "I could not produce a response. Please try the request again."

    @staticmethod
    def _cache_sources(tool_name: str) -> tuple[Path, ...]:
        if tool_name in {"get_purchase_statistics", "get_visitor_statistics", "get_monthly_statistics"}:
            return (data_functions.DATA_PATH,)
        if tool_name == "get_model_info":
            return (model_functions.MODEL_PATH, model_functions.CONFIG_PATH, model_functions.SPLIT_PATH)
        if tool_name == "get_model_performance":
            return (data_functions.FINAL_RESULTS_PATH,)
        return ()

    def _source_signature(self, tool_name: str) -> tuple[tuple[str, int, int], ...]:
        signature: list[tuple[str, int, int]] = []
        for source in self._cache_sources(tool_name):
            try:
                stat = source.stat()
                signature.append((str(source), stat.st_mtime_ns, stat.st_size))
            except OSError:
                signature.append((str(source), 0, 0))
        return tuple(signature)

    def _cached_tool_result(
        self, tool_name: str, arguments: object = None
    ) -> tuple[agent_tools.ToolResult, bool]:
        """Execute a stable approved tool and cache only successful source-backed results."""
        if arguments not in (None, {}):
            return agent_tools.execute_tool(tool_name, arguments), False
        sources = self._cache_sources(tool_name)
        if not sources:
            return agent_tools.execute_tool(tool_name, arguments), False
        signature = self._source_signature(tool_name)
        cached = self._stable_cache.get(tool_name)
        if cached is not None and cached[0] == signature:
            return cached[1], True
        result = agent_tools.execute_tool(tool_name, {})
        if result.get("success") is True:
            self._stable_cache[tool_name] = (signature, result)
        return result, False

    @staticmethod
    def _result_payload(result: agent_tools.ToolResult) -> object | None:
        return result.get("result") if result.get("success") is True else None

    def _format_fast_result(self, user_message: str, tool_name: str, result: agent_tools.ToolResult) -> str:
        payload = self._result_payload(result)
        if payload is None:
            error_value = result.get("error")
            error = _required_mapping(error_value, "The tool error") if error_value is not None else {}
            message = error.get("message", "the approved tool failed.")
            safe_message = message if isinstance(message, str) else "the approved tool failed."
            return f"I could not complete that request: {safe_message}"
        try:
            lower = user_message.lower()
            if tool_name == "get_purchase_statistics":
                data = _required_mapping(payload, "Purchase statistics")
                no_purchase_sessions = _required_integer(data, "no_purchase_sessions", "Purchase statistics")
                total_sessions = _required_integer(data, "total_sessions", "Purchase statistics")
                purchase_rate = _required_number(data, "purchase_rate", "Purchase statistics")
                purchase_sessions = _required_integer(data, "purchase_sessions", "Purchase statistics")
                parts: list[str] = []
                if "non-purchase" in lower or "no purchase" in lower or "did not result" in lower:
                    parts.append(f"{no_purchase_sessions:,} sessions did not result in a purchase")
                if "total" in lower and "session" in lower:
                    parts.append(f"there were {total_sessions:,} total sessions")
                if "rate" in lower or "percentage" in lower or "percent" in lower:
                    parts.append(f"the historical purchase rate was {purchase_rate * 100:.2f}%")
                if "how many" in lower and "purchase" in lower:
                    parts.append(f"{purchase_sessions:,} sessions resulted in a purchase")
                if not parts:
                    parts.append(f"{purchase_sessions:,} sessions resulted in a purchase")
                return "According to the historical dataset, " + "; ".join(parts) + "."
            if tool_name == "get_model_info":
                data = _required_mapping(payload, "Model information")
                parameters = _required_mapping(data.get("model_parameters"), "Model parameters")
                n_estimators = _required_integer(parameters, "n_estimators", "Model parameters")
                algorithm = _required_text(data, "algorithm", "Model information")
                feature_count = _required_integer(data, "feature_count", "Model information")
                decision_threshold = _required_number(data, "decision_threshold", "Model information")
                selected_features_value = data.get("selected_features")
                if not isinstance(selected_features_value, list) or not all(
                    isinstance(feature, str) for feature in selected_features_value
                ):
                    raise ValueError("Model information did not contain valid selected features.")
                selected_features = selected_features_value
                request = _direct_model_info_request(user_message)
                if request is not None and request[0] == "feature_list":
                    requested_count = request[1] if request[1] is not None else len(selected_features)
                    if requested_count < 1 or requested_count > len(selected_features):
                        return (
                            f"I can list between 1 and {len(selected_features)} "
                            "features from the saved model."
                        )
                    listed_features = selected_features[:requested_count]
                    return "The saved model features are: " + ", ".join(listed_features) + "."
                if request is not None and request[0] == "feature_count":
                    return f"The saved model uses {feature_count} input features."
                if request is not None and request[0] == "threshold":
                    return f"The saved model decision threshold is {decision_threshold:.2f}."
                if request is not None and request[0] == "model":
                    return f"The saved model is a {algorithm}."
                if request is not None and request[0] == "trees":
                    return f"The saved Random Forest contains {n_estimators} decision trees."
                return (
                    f"The saved model is a {algorithm} with {feature_count} configured features "
                    f"and a decision threshold of {decision_threshold:.2f}."
                )
            if tool_name == "get_model_performance":
                data = _required_mapping(payload, "Model performance")
                metrics = _required_mapping(data.get("metrics"), "Model metrics")
                requested = "f1"
                for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
                    if metric.replace("_", "-") in lower or metric in lower:
                        requested = metric
                        break
                metric_data = _required_mapping(metrics.get(requested), f"Metric {requested}")
                value = _required_number(metric_data, "mean", f"Metric {requested}")
                return (
                    f"The saved development cross-validation {requested.replace('_', ' ')} mean is {value:.4f}. "
                    "This is not independent held-out test performance."
                )
            if tool_name == "predict_purchase":
                data = _required_mapping(payload, "Purchase prediction")
                prediction_label = _required_text(data, "prediction_label", "Purchase prediction")
                purchase_score = _required_number(data, "purchase_score", "Purchase prediction")
                decision_threshold = _required_number(data, "decision_threshold", "Purchase prediction")
                return (
                    f"The model predicts {prediction_label} with an uncalibrated purchase score of "
                    f"{purchase_score:.3f}; the decision threshold is {decision_threshold:.2f}."
                )
        except (TypeError, ValueError):
            return "The approved tool returned a result, but I could not format it safely."
        return "The approved tool returned a result, but I could not format it safely."

    def _fast_finish(
        self,
        response: str,
        *,
        tool_name: str | None,
        tool_seconds: float,
        cache_hit: bool = False,
        started: float,
    ) -> str:
        self._history.append({"role": "assistant", "content": response})
        self._trim_history()
        self.last_timings = {
            "initial_response_seconds": 0.0,
            "tool_execution_seconds": tool_seconds,
            "final_response_seconds": 0.0,
            "total_seconds": time.perf_counter() - started,
            "llm_response_count": 0,
            "used_llm": False,
            "execution_path": "deterministic",
            "tool_names": [tool_name] if tool_name else [],
            "cache_hit": cache_hit,
        }
        return response

    def _customer_state_is_complete(self) -> bool:
        if self.missing_customer_features or self._unresolved_feature_errors:
            return False
        try:
            model_functions.validate_input(self._customer_features)
        except (TypeError, ValueError):
            return False
        return True

    def _try_fast_path(self, user_message: str, prediction_request: bool, started: float) -> str | None:
        lower = user_message.lower()
        if _is_simple_greeting(user_message):
            return self._fast_finish(
                "Hello! I can help with historical shopping behavior, the Random Forest model, and validated purchase predictions.",
                tool_name=None,
                tool_seconds=0.0,
                started=started,
            )
        if self._turn_input_errors and not prediction_request:
            return self._fast_finish(
                "I could not store that customer value. " + "; ".join(self._turn_input_errors),
                tool_name=None,
                tool_seconds=0.0,
                started=started,
            )
        if prediction_request and self._customer_state_is_complete() and not _requires_reasoning(user_message):
            tool_started = time.perf_counter()
            result, cache_hit = self._cached_tool_result("predict_purchase", self._customer_features)
            response = self._format_fast_result(user_message, "predict_purchase", result)
            return self._fast_finish(
                response,
                tool_name="predict_purchase",
                tool_seconds=time.perf_counter() - tool_started,
                cache_hit=cache_hit,
                started=started,
            )

        if "individual session" in lower and ("rate" in lower or "mean" in lower):
            tool_started = time.perf_counter()
            result, cache_hit = self._cached_tool_result("get_purchase_statistics")
            payload = self._result_payload(result)
            if payload is not None:
                try:
                    data = _required_mapping(payload, "Purchase statistics")
                    purchase_rate = _required_number(data, "purchase_rate", "Purchase statistics")
                except (TypeError, ValueError):
                    pass
                else:
                    response = (
                        f"The historical purchase rate was {purchase_rate * 100:.2f}%. "
                        "It describes the overall dataset, not a guaranteed outcome for an individual session."
                    )
                    return self._fast_finish(
                        response,
                        tool_name="get_purchase_statistics",
                        tool_seconds=time.perf_counter() - tool_started,
                        cache_hit=cache_hit,
                        started=started,
                    )

        if "compare" not in lower and "month" not in lower and "visitor" not in lower:
            if (
                ("session" in lower and "purchase" in lower and (
                    "how many" in lower or "total" in lower or "rate" in lower or "percentage" in lower
                ))
                or "purchase rate" in lower
            ):
                tool_name = "get_purchase_statistics"
                tool_started = time.perf_counter()
                result, cache_hit = self._cached_tool_result(tool_name)
                response = self._format_fast_result(user_message, tool_name, result)
                return self._fast_finish(
                    response,
                    tool_name=tool_name,
                    tool_seconds=time.perf_counter() - tool_started,
                    cache_hit=cache_hit,
                    started=started,
                )
        model_info_request = _direct_model_info_request(user_message)
        if model_info_request is not None:
            tool_name = "get_model_info"
            tool_started = time.perf_counter()
            result, cache_hit = self._cached_tool_result(tool_name)
            response = self._format_fast_result(user_message, tool_name, result)
            return self._fast_finish(
                response,
                tool_name=tool_name,
                tool_seconds=time.perf_counter() - tool_started,
                cache_hit=cache_hit,
                started=started,
            )
        metric_words = ("f1", "accuracy", "precision", "recall", "roc_auc", "average precision")
        if any(word in lower for word in metric_words) and not _requires_reasoning(user_message):
            tool_name = "get_model_performance"
            tool_started = time.perf_counter()
            result, cache_hit = self._cached_tool_result(tool_name)
            response = self._format_fast_result(user_message, tool_name, result)
            return self._fast_finish(
                response,
                tool_name=tool_name,
                tool_seconds=time.perf_counter() - tool_started,
                cache_hit=cache_hit,
                started=started,
            )
        return None

    def _missing_input_response(self) -> str:
        if self._turn_input_errors:
            details = " Invalid values were rejected: " + "; ".join(self._turn_input_errors)
        else:
            details = ""
        missing = ", ".join(self.missing_customer_features) or "the corrected feature values"
        return (
            "I cannot run a purchase prediction yet. Please provide these missing "
            f"customer session features: {missing}.{details} I will not guess or apply defaults."
        )

    def chat(self, user_message: str) -> str:
        """Process one user turn through the bounded native-tool loop."""
        started = time.perf_counter()
        text = user_message.strip()
        if not text:
            return "Please enter a question or shopping-session detail."
        if text.lower() in {"reset", "/reset", "reset conversation"}:
            self.reset_conversation()
            return "Conversation and customer session state reset."

        self._update_customer_state(text)
        prediction_request = _is_prediction_request(text)
        self._history.append({"role": "user", "content": text})

        if prediction_request and (self.missing_customer_features or self._turn_input_errors):
            response = self._missing_input_response()
            self._history.append({"role": "assistant", "content": response})
            self._trim_history()
            elapsed = time.perf_counter() - started
            self.last_timings = {
                "initial_response_seconds": 0.0,
                "tool_execution_seconds": 0.0,
                "final_response_seconds": 0.0,
                "total_seconds": elapsed,
                "llm_response_count": 0,
                "used_llm": False,
                "execution_path": "validation",
                "tool_names": [],
                "cache_hit": False,
            }
            return response

        fast_response = self._try_fast_path(text, prediction_request, started)
        if fast_response is not None:
            return fast_response

        options = PREDICTION_OPTIONS if prediction_request and not self.missing_customer_features else SHORT_OPTIONS
        cache: dict[str, agent_tools.ToolResult] = {}
        tool_execution_seconds = 0.0
        initial_response_seconds: float | None = None
        final_response_seconds: float | None = None
        response_count = 0
        native_tool_names: list[str] = []
        response_metadata: list[dict[str, object]] = []

        for round_index in range(MAX_TOOL_ROUNDS + 1):
            if time.perf_counter() - started >= TURN_BUDGET_SECONDS:
                message = "I reached the safe time budget for this request. Please try a simpler question."
                self._history.append({"role": "assistant", "content": message})
                self._trim_history()
                self.last_timings = {
                    "initial_response_seconds": initial_response_seconds or 0.0,
                    "tool_execution_seconds": tool_execution_seconds,
                    "final_response_seconds": final_response_seconds or 0.0,
                    "total_seconds": time.perf_counter() - started,
                    "llm_response_count": response_count,
                    "used_llm": True,
                    "execution_path": "native_qwen_budget_error",
                    "tool_names": native_tool_names,
                    "cache_hit": False,
                    "response_metadata": response_metadata,
                }
                return message
            try:
                request_started = time.perf_counter()
                response = self.client.chat(
                    model=self.model,
                    messages=self._messages_for_model(),
                    tools=agent_tools.get_available_tools(),
                    think=False,
                    options=options,
                    keep_alive=KEEP_ALIVE,
                )
                request_elapsed = time.perf_counter() - request_started
            except Exception as error:
                message = "I could not reach the local shopping assistant service. Please try again."
                self._history.append({"role": "assistant", "content": message})
                self._trim_history()
                self.last_timings = {
                    "initial_response_seconds": initial_response_seconds or 0.0,
                    "tool_execution_seconds": tool_execution_seconds,
                    "final_response_seconds": final_response_seconds or 0.0,
                    "total_seconds": time.perf_counter() - started,
                    "llm_response_count": response_count,
                    "used_llm": True,
                    "execution_path": "native_qwen_error",
                    "tool_names": native_tool_names,
                    "cache_hit": False,
                    "response_metadata": response_metadata,
                }
                _ = error
                return message

            response_count += 1
            response_metadata.append(self._response_metadata(response))
            if initial_response_seconds is None:
                initial_response_seconds = request_elapsed
            calls = list(response.message.tool_calls or ())
            if not calls:
                final_response_seconds = request_elapsed
                answer = self._safe_response_text(response.message.content)
                self._history.append(response.message if response.message.content else {"role": "assistant", "content": answer})
                self._trim_history()
                self.last_timings = {
                    "initial_response_seconds": initial_response_seconds,
                    "tool_execution_seconds": tool_execution_seconds,
                    "final_response_seconds": final_response_seconds,
                    "total_seconds": time.perf_counter() - started,
                    "llm_response_count": response_count,
                    "used_llm": True,
                    "execution_path": "native_qwen",
                    "tool_names": native_tool_names,
                    "cache_hit": False,
                    "response_metadata": response_metadata,
                }
                return answer

            self._history.append(response.message)
            native_tool_names.extend(call.function.name for call in calls)
            if round_index >= MAX_TOOL_ROUNDS:
                for call in calls:
                    tool_name = call.function.name
                    result = self._tool_error(
                        tool_name,
                        "tool_round_limit",
                        "The maximum number of tool-calling rounds was reached.",
                    )
                    self._history.append(
                        {
                            "role": "tool",
                            "tool_name": tool_name,
                            "content": json.dumps(result, sort_keys=True),
                        }
                    )
                answer = "I reached the safe tool-calling limit. Please ask the question again."
                self._history.append({"role": "assistant", "content": answer})
                self._trim_history()
                self.last_timings = {
                    "initial_response_seconds": initial_response_seconds or 0.0,
                    "tool_execution_seconds": tool_execution_seconds,
                    "final_response_seconds": 0.0,
                    "total_seconds": time.perf_counter() - started,
                    "llm_response_count": response_count,
                    "used_llm": True,
                    "execution_path": "native_qwen_budget_error",
                    "tool_names": native_tool_names,
                    "cache_hit": False,
                    "response_metadata": response_metadata,
                }
                return answer

            for call in calls:
                tool_name = call.function.name
                arguments = dict(call.function.arguments)
                tool_started = time.perf_counter()
                result = self._execute_requested_tool(tool_name, arguments, cache)
                tool_execution_seconds += time.perf_counter() - tool_started
                self._history.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": json.dumps(result, sort_keys=True, allow_nan=False),
                    }
                )

        return "I could not complete the request safely. Please try again."


def main() -> int:
    """Run the reusable agent as a simple terminal chat."""
    assistant = ShoppingAssistant()
    print("Smart Shopping Assistant")
    print("Type 'reset' to clear the conversation or 'exit' to quit.")
    try:
        while True:
            try:
                user_message = input("\nYou: ").strip()
            except EOFError:
                print()
                break
            if user_message.lower() in {"exit", "quit"}:
                break
            if not user_message:
                continue
            print(f"Assistant: {assistant.chat(user_message)}")
    except KeyboardInterrupt:
        print("\nGoodbye.")
    finally:
        assistant.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

