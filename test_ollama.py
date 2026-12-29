"""Step 07.1: verify Python communication with the local Ollama model."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import ollama

from data_functions import get_purchase_statistics


OLLAMA_HOST = "http://localhost:11434"
MODEL = "qwen3.5:4b-q4_K_M"
OPTIONS = {
    "num_ctx": 4096,
    "temperature": 0.2,
    "num_predict": 128,
}


def verify_environment(client: ollama.Client) -> None:
    """Verify that the local API is reachable and the selected model is installed."""
    models = client.list().models
    installed_models = {model.model for model in models}
    if MODEL not in installed_models:
        raise RuntimeError(
            f"The selected model '{MODEL}' is not installed in Ollama. "
            "Install it before running this test."
        )

    print("Ollama API connection: OK")
    print(f"Selected model: {MODEL} (installed)")
    print("Ollama Python SDK: 0.6.5")


def response_tokens_per_second(response: ollama.ChatResponse) -> float | None:
    """Return generated tokens per second when Ollama supplies both measurements."""
    if response.eval_count is None or response.eval_duration is None:
        return None
    if response.eval_duration <= 0:
        return None
    return response.eval_count / (response.eval_duration / 1_000_000_000)


def print_response_timing(label: str, response: ollama.ChatResponse, elapsed: float) -> None:
    """Print wall-clock timing and Ollama generation timing for one response."""
    tokens_per_second = response_tokens_per_second(response)
    print(f"{label} wall-clock response time: {elapsed:.3f} seconds")
    if tokens_per_second is None:
        print(f"{label} tokens per second: unavailable")
    else:
        print(f"{label} tokens per second: {tokens_per_second:.2f}")


def timed_chat(
    client: ollama.Client,
    messages: list[dict[str, Any] | ollama.Message],
    *,
    tools: list[Any] | None = None,
    keep_alive: float | str | None = None,
) -> tuple[ollama.ChatResponse, float]:
    """Send one non-streaming chat request and measure its wall-clock duration."""
    started = time.perf_counter()
    response = client.chat(
        model=MODEL,
        messages=messages,
        tools=tools,
        think=False,
        options=OPTIONS,
        keep_alive=keep_alive,
    )
    elapsed = time.perf_counter() - started
    return response, elapsed


def run_cold_and_warm_test(client: ollama.Client) -> None:
    """Measure a request after unloading the model and an immediately warm request."""
    timing_message: list[dict[str, Any] | ollama.Message] = [
        {"role": "user", "content": "Reply with: Ollama connection works."}
    ]

    print("Preparing the cold-start measurement by unloading the model...")
    client.chat(
        model=MODEL,
        messages=timing_message,
        think=False,
        options=OPTIONS,
        keep_alive=0.0,
    )

    cold_response, cold_elapsed = timed_chat(
        client,
        timing_message,
        keep_alive="5m",
    )
    print_response_timing("Cold-start", cold_response, cold_elapsed)
    print(f"Cold-start response: {cold_response.message.content or '[empty]'}")

    warm_response, warm_elapsed = timed_chat(
        client,
        timing_message,
        keep_alive="5m",
    )
    print_response_timing("Warm", warm_response, warm_elapsed)
    print(f"Warm response: {warm_response.message.content or '[empty]'}")


def run_tool_call_test(client: ollama.Client) -> bool:
    """Verify that the model requests and receives the real purchase-statistics tool."""
    expected_statistics = get_purchase_statistics()
    messages: list[dict[str, Any] | ollama.Message] = [
        {
            "role": "system",
            "content": (
                "Answer using the provided tool. For the user's question, you must call "
                "get_purchase_statistics and use its returned values. Do not estimate or "
                "invent statistics."
            ),
        },
        {
            "role": "user",
            "content": "How many shopping sessions resulted in a purchase?",
        },
    ]

    started = time.perf_counter()
    first_response, first_elapsed = timed_chat(
        client,
        messages,
        tools=[get_purchase_statistics],
        keep_alive="5m",
    )
    requested_tool_calls = first_response.message.tool_calls or []
    requested_tool_names = [call.function.name for call in requested_tool_calls]
    print(f"Tool-call request names: {requested_tool_names}")
    print(f"Tool-call first response time: {first_elapsed:.3f} seconds")

    if requested_tool_names != ["get_purchase_statistics"]:
        print("Tool-calling test: FAILED (the expected tool was not requested exactly once)")
        return False

    tool_results: list[dict[str, int | float]] = []
    messages.append(first_response.message)
    for tool_call in requested_tool_calls:
        arguments = tool_call.function.arguments
        if arguments:
            print(f"Tool-call test: FAILED (unexpected arguments: {arguments})")
            return False
        tool_result = get_purchase_statistics()
        tool_results.append(tool_result)
        messages.append(
            {
                "role": "tool",
                "content": json.dumps(tool_result, sort_keys=True),
            }
        )

    final_response, final_elapsed = timed_chat(
        client,
        messages,
        tools=[get_purchase_statistics],
        keep_alive="5m",
    )
    total_elapsed = time.perf_counter() - started
    final_answer = final_response.message.content or ""
    actual_result = tool_results[0]
    normalized_answer = final_answer.replace(",", "")
    purchase_count = int(actual_result["purchase_sessions"])
    count_is_in_answer = re.search(
        rf"(?<!\d){purchase_count}(?!\d)", normalized_answer
    ) is not None
    result_is_actual = actual_result == expected_statistics
    succeeded = result_is_actual and count_is_in_answer

    print(f"Python tool result: {json.dumps(actual_result, sort_keys=True)}")
    print(f"Expected dataset result: {json.dumps(expected_statistics, sort_keys=True)}")
    print(f"Qwen final answer: {final_answer or '[empty]'}")
    print(f"Tool-call final response time: {final_elapsed:.3f} seconds")
    print(f"Tool-call total round-trip time: {total_elapsed:.3f} seconds")
    print_response_timing("Tool-call final response", final_response, final_elapsed)
    print(f"Tool result matches dataset statistics: {'YES' if result_is_actual else 'NO'}")
    print(f"Final answer contains actual purchase count ({purchase_count}): {'YES' if count_is_in_answer else 'NO'}")
    print(f"Tool-calling test: {'SUCCEEDED' if succeeded else 'FAILED'}")
    return succeeded


def main() -> int:
    """Run the Step 07.1 connection, timing, and basic tool-calling checks."""
    client = ollama.Client(host=OLLAMA_HOST)
    try:
        verify_environment(client)
        run_cold_and_warm_test(client)
        tool_test_succeeded = run_tool_call_test(client)
    except ConnectionError as error:
        print(f"Connection error: {error}")
        print("Make sure Ollama is running at http://localhost:11434.")
        return 1
    except ollama.ResponseError as error:
        error_text = str(error)
        if "not found" in error_text.lower() or "model" in error_text.lower():
            print(f"Model/API error: {error_text}")
            print(f"Make sure the selected model '{MODEL}' is installed and available.")
        else:
            print(f"Ollama API error: {error_text}")
        return 1
    except RuntimeError as error:
        print(f"Environment error: {error}")
        return 1
    finally:
        client.close()

    return 0 if tool_test_succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
