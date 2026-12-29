"""Allowlisted Ollama tools for the Step 07.2 shopping assistant stage."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Callable, Mapping

import data_functions
import model_functions


ToolSchema = dict[str, object]
ToolResult = dict[str, object]
ToolHandler = Callable[[Mapping[str, object]], object]


@dataclass(frozen=True)
class ToolDefinition:
    """Description and safe Python handler for one approved tool."""

    name: str
    description: str
    schema: ToolSchema
    handler: ToolHandler


def _property(
    value_type: str | list[str],
    description: str,
    *,
    minimum: int | float | None = None,
    maximum: int | float | None = None,
    enum: list[object] | None = None,
) -> dict[str, object]:
    """Build one readable JSON Schema property."""
    result: dict[str, object] = {"type": value_type, "description": description}
    if minimum is not None:
        result["minimum"] = minimum
    if maximum is not None:
        result["maximum"] = maximum
    if enum is not None:
        result["enum"] = enum
    return result


PREDICTION_FEATURES = [
    "Administrative",
    "Informational",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "VisitorType",
    "Weekend",
    "Month",
    "Administrative_Duration",
    "Informational_Duration",
    "TrafficType",
    "SpecialDay",
]


PREDICTION_SCHEMA: ToolSchema = {
    "type": "function",
    "function": {
        "name": "predict_purchase",
        "description": (
            "Predict whether one shopping session will result in a purchase. "
            "All 13 observed session features are required; never invent missing values. "
            "The returned purchase_score is an uncalibrated model score, not a guaranteed probability."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "Administrative": _property(
                    "integer", "Number of administrative pages viewed.", minimum=0
                ),
                "Informational": _property(
                    "integer", "Number of informational pages viewed.", minimum=0
                ),
                "ProductRelated": _property(
                    "integer", "Number of product-related pages viewed.", minimum=0
                ),
                "ProductRelated_Duration": _property(
                    "number", "Seconds spent on product-related pages.", minimum=0
                ),
                "BounceRates": _property(
                    "number", "Session bounce rate from 0 through 1.", minimum=0, maximum=1
                ),
                "ExitRates": _property(
                    "number", "Session exit rate from 0 through 1.", minimum=0, maximum=1
                ),
                "VisitorType": _property(
                    "string",
                    "Visitor category from the historical dataset.",
                    enum=["Returning_Visitor", "New_Visitor", "Other"],
                ),
                "Weekend": _property(
                    ["boolean", "integer"],
                    "Whether the session occurred on a weekend; use true, false, 0, or 1.",
                    enum=[True, False, 0, 1],
                ),
                "Month": _property(
                    "string",
                    "Calendar month from the historical dataset.",
                    enum=["Feb", "Mar", "May", "Oct", "June", "Jul", "Aug", "Nov", "Sep", "Dec"],
                ),
                "Administrative_Duration": _property(
                    "number", "Seconds spent on administrative pages.", minimum=0
                ),
                "Informational_Duration": _property(
                    "number", "Seconds spent on informational pages.", minimum=0
                ),
                "TrafficType": _property(
                    "integer",
                    "Traffic source category from 1 through 20.",
                    enum=list(range(1, 21)),
                ),
                "SpecialDay": _property(
                    "number", "Closeness to a special day from 0 through 1.", minimum=0, maximum=1
                ),
            },
            "required": PREDICTION_FEATURES,
            "additionalProperties": False,
        },
    },
}


def _no_arguments(arguments: Mapping[str, object], tool_name: str) -> None:
    if arguments:
        raise ValueError(f"{tool_name} does not accept arguments.")


def _predict_purchase(arguments: Mapping[str, object]) -> object:
    """Validate the complete input before calling the existing inference function."""
    model_functions.validate_input(arguments)
    return model_functions.predict_purchase(arguments)


def _get_model_info(arguments: Mapping[str, object]) -> object:
    _no_arguments(arguments, "get_model_info")
    return model_functions.get_model_info()


def _get_purchase_statistics(arguments: Mapping[str, object]) -> object:
    _no_arguments(arguments, "get_purchase_statistics")
    return data_functions.get_purchase_statistics()


def _get_visitor_statistics(arguments: Mapping[str, object]) -> object:
    _no_arguments(arguments, "get_visitor_statistics")
    return data_functions.get_visitor_statistics()


def _get_monthly_statistics(arguments: Mapping[str, object]) -> object:
    _no_arguments(arguments, "get_monthly_statistics")
    return data_functions.get_monthly_statistics()


def _get_model_performance(arguments: Mapping[str, object]) -> object:
    _no_arguments(arguments, "get_model_performance")
    return data_functions.get_model_performance()


def _simple_schema(name: str, description: str) -> ToolSchema:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }


_TOOL_REGISTRY: dict[str, ToolDefinition] = {
    "predict_purchase": ToolDefinition(
        "predict_purchase",
        "Predict one session's purchase outcome from all 13 validated session features.",
        PREDICTION_SCHEMA,
        _predict_purchase,
    ),
    "get_model_info": ToolDefinition(
        "get_model_info",
        "Return the saved Random Forest configuration, feature list, and training metadata.",
        _simple_schema(
            "get_model_info",
            "Return the saved Random Forest configuration, feature list, and training metadata.",
        ),
        _get_model_info,
    ),
    "get_purchase_statistics": ToolDefinition(
        "get_purchase_statistics",
        "Return overall historical session counts and the historical purchase rate.",
        _simple_schema(
            "get_purchase_statistics",
            "Return overall historical session counts and the historical purchase rate.",
        ),
        _get_purchase_statistics,
    ),
    "get_visitor_statistics": ToolDefinition(
        "get_visitor_statistics",
        "Compare historical session counts, purchases, and purchase rates by visitor type.",
        _simple_schema(
            "get_visitor_statistics",
            "Compare historical session counts, purchases, and purchase rates by visitor type.",
        ),
        _get_visitor_statistics,
    ),
    "get_monthly_statistics": ToolDefinition(
        "get_monthly_statistics",
        "Return historical session counts, purchases, and purchase rates for each month.",
        _simple_schema(
            "get_monthly_statistics",
            "Return historical session counts, purchases, and purchase rates for each month.",
        ),
        _get_monthly_statistics,
    ),
    "get_model_performance": ToolDefinition(
        "get_model_performance",
        "Return the final model's saved development cross-validation metrics and evaluation protocol.",
        _simple_schema(
            "get_model_performance",
            "Return the final model's saved development cross-validation metrics and evaluation protocol.",
        ),
        _get_model_performance,
    ),
}


def get_available_tools() -> list[ToolSchema]:
    """Return independent native Ollama schemas for the six approved tools."""
    return [copy.deepcopy(definition.schema) for definition in _TOOL_REGISTRY.values()]


def get_tool(tool_name: str) -> ToolDefinition | None:
    """Look up one approved tool without executing it."""
    return _TOOL_REGISTRY.get(tool_name)


def _error(tool_name: str, error_type: str, message: str) -> ToolResult:
    return {
        "success": False,
        "tool_name": tool_name,
        "error": {"type": error_type, "message": message},
    }


def execute_tool(
    tool_name: str,
    arguments: object | None = None,
) -> ToolResult:
    """Validate and execute one tool from the explicit registry allowlist."""
    definition = get_tool(tool_name)
    if definition is None:
        return _error(tool_name, "unknown_tool", f"Unknown tool: {tool_name}")

    if arguments is None:
        normalized_arguments: Mapping[str, object] = {}
    elif not isinstance(arguments, Mapping):
        return _error(
            tool_name,
            "invalid_arguments",
            "Tool arguments must be a JSON object.",
        )
    else:
        normalized_arguments = dict(arguments)

    try:
        result = definition.handler(normalized_arguments)
    except (TypeError, ValueError) as error:
        return _error(tool_name, "validation_error", str(error))
    except Exception as error:  # Keep tool failures structured for the model.
        return _error(tool_name, "execution_error", str(error))

    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        return _error(tool_name, "serialization_error", str(error))
    return {"success": True, "tool_name": tool_name, "result": result}

