"""Simple Streamlit UI for the Smart Shopping Assistant project."""

from __future__ import annotations

from collections.abc import Mapping

import altair as alt
import pandas as pd
import streamlit as st

import agent_tools
import data_functions
import model_functions
from agent import MODEL, OLLAMA_HOST, ShoppingAssistant


PAGES = ("Dashboard", "AI Assistant", "Purchase Prediction")


def _mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _show_dashboard() -> None:
    st.header("Dashboard")
    st.caption("A compact view of shopping behavior and the saved Random Forest model.")

    try:
        statistics = data_functions.get_purchase_statistics()
        visitor_statistics = data_functions.get_visitor_statistics()
        monthly_statistics = data_functions.get_monthly_statistics()
        model_info = model_functions.get_model_info()
        performance = data_functions.get_model_performance()
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"The dashboard could not load project data: {error}")
        return

    total_sessions = statistics["total_sessions"]
    purchase_sessions = statistics["purchase_sessions"]
    no_purchase_sessions = statistics["no_purchase_sessions"]
    purchase_rate = statistics["purchase_rate"]
    metrics = _mapping(performance.get("metrics"))
    f1_data = _mapping(metrics.get("f1")) if metrics is not None else None
    f1_score = _number(f1_data.get("mean")) if f1_data is not None else None

    st.subheader("Shopping overview")
    metric_columns = st.columns(4)
    overview_metrics = (
        ("Total sessions", f"{total_sessions:,}"),
        ("Purchase sessions", f"{purchase_sessions:,}"),
        ("Non-purchase sessions", f"{no_purchase_sessions:,}"),
        ("Historical purchase rate", f"{purchase_rate * 100:.2f}%"),
    )
    for column, (label, value) in zip(metric_columns, overview_metrics):
        with column.container(border=True):
            st.metric(label, value)

    st.subheader("Saved model summary")
    model_columns = st.columns(4)
    threshold = _number(model_info["decision_threshold"])
    model_metrics = (
        ("Algorithm", str(model_info["algorithm"])),
        ("Features", str(model_info["feature_count"])),
        ("Decision threshold", f"{threshold:.2f}" if threshold is not None else "Unavailable"),
        ("Best cross-validation F1", f"{f1_score:.4f}" if f1_score is not None else "Unavailable"),
    )
    for column, (label, value) in zip(model_columns, model_metrics):
        with column.container(border=True):
            st.caption(label)
            st.markdown(f"**{value}**")

    st.subheader("Development cross-validation performance")
    st.caption("These are development cross-validation results, not independent held-out test results.")
    if metrics is None:
        st.warning("The saved performance report does not contain readable metrics.")
    else:
        performance_columns = st.columns(4)
        for column, metric_name in zip(performance_columns, ("accuracy", "precision", "recall", "f1")):
            metric_data = _mapping(metrics.get(metric_name))
            mean = _number(metric_data.get("mean")) if metric_data is not None else None
            standard_deviation = _number(metric_data.get("std")) if metric_data is not None else None
            with column.container(border=True):
                st.metric(
                    metric_name.upper() if metric_name == "f1" else metric_name.title(),
                    f"{mean:.4f}" if mean is not None else "Unavailable",
                )
                if standard_deviation is not None:
                    st.caption(f"Std. dev.: {standard_deviation:.4f}")

    st.subheader("Historical charts")
    st.caption("Charts are generated from the current project data at runtime.")
    purchase_chart, visitor_chart = st.columns(2)
    with purchase_chart.container(border=True):
        st.markdown("**Purchase distribution**")
        purchase_distribution = pd.DataFrame(
            {
                "Session type": ["Purchase", "No purchase"],
                "Sessions": [purchase_sessions, no_purchase_sessions],
            }
        ).set_index("Session type")
        st.bar_chart(purchase_distribution, y="Sessions", color="#4C78A8", height=280, width="stretch")

    with visitor_chart.container(border=True):
        st.markdown("**Purchase rate by visitor type**")
        visitor_chart_data = pd.DataFrame(visitor_statistics)
        visitor_chart_data["Purchase rate (%)"] = visitor_chart_data["purchase_rate"] * 100
        visitor_chart_data = visitor_chart_data.set_index("visitor_type")[["Purchase rate (%)"]]
        st.bar_chart(visitor_chart_data, y="Purchase rate (%)", color="#59A14F", height=280, width="stretch")

    with st.container(border=True):
        st.markdown("**Monthly purchase rate**")
        monthly_chart_data = pd.DataFrame(monthly_statistics)
        monthly_chart_data["Purchase rate (%)"] = monthly_chart_data["purchase_rate"] * 100
        monthly_chart = (
            alt.Chart(monthly_chart_data)
            .mark_line(point=True, color="#F28E2B")
            .encode(
                x=alt.X(
                    "month:N",
                    sort=list(data_functions.MONTH_ORDER),
                    title="Month",
                ),
                y=alt.Y(
                    "Purchase rate (%):Q",
                    title="Purchase rate (%)",
                    scale=alt.Scale(domain=[0, 100]),
                ),
                tooltip=[
                    alt.Tooltip("month:N", title="Month"),
                    alt.Tooltip("Purchase rate (%):Q", title="Purchase rate", format=".2f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(monthly_chart, width="stretch")

    with st.expander("Historical breakdown tables"):
        st.write("Visitor type")
        st.dataframe(pd.DataFrame(visitor_statistics), hide_index=True, width="stretch")
        st.write("Month")
        st.dataframe(pd.DataFrame(monthly_statistics), hide_index=True, width="stretch")


def _get_assistant() -> ShoppingAssistant:
    stored_assistant = st.session_state.get("assistant")
    if isinstance(stored_assistant, ShoppingAssistant):
        return stored_assistant
    assistant = ShoppingAssistant()
    st.session_state["assistant"] = assistant
    return assistant


def _get_chat_messages() -> list[dict[str, str]]:
    stored_messages = st.session_state.get("chat_messages")
    if not isinstance(stored_messages, list):
        stored_messages = []
        st.session_state["chat_messages"] = stored_messages
    messages: list[dict[str, str]] = []
    for message in stored_messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if isinstance(role, str) and isinstance(content, str):
            messages.append({"role": role, "content": content})
    return messages


def _show_ai_assistant() -> None:
    st.header("AI Assistant")
    st.caption("Ask about historical shopping behavior, the saved model, or validated predictions.")
    assistant = _get_assistant()
    messages = _get_chat_messages()

    if st.button("Reset conversation", key="reset_agent_conversation"):
        assistant.reset_conversation()
        st.session_state["chat_messages"] = []
        st.rerun()

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_message = st.chat_input("Ask the Smart Shopping Assistant")
    if user_message:
        messages.append({"role": "user", "content": user_message})
        st.session_state["chat_messages"] = messages
        with st.chat_message("user"):
            st.markdown(user_message)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = assistant.chat(user_message)
                except (ConnectionError, OSError, RuntimeError, TimeoutError) as error:
                    response = f"I could not reach the local assistant service. Please try again. ({error})"
                except Exception:
                    response = "I could not complete that request safely. Please try again."
            st.markdown(response)
        messages.append({"role": "assistant", "content": response})
        st.session_state["chat_messages"] = messages


def _show_purchase_prediction() -> None:
    st.header("Purchase Prediction")
    st.caption("Provide all 13 session features explicitly. This page uses the saved model directly and does not require Ollama.")

    try:
        categories = model_functions._supported_categories()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"The prediction categories could not be loaded: {error}")
        return

    visitor_options = sorted(str(value) for value in categories["VisitorType"])
    month_order = [month for month in data_functions.MONTH_ORDER if month in categories["Month"]]
    traffic_options = sorted(int(value) for value in categories["TrafficType"])

    with st.form("purchase_prediction_form"):
        st.write("Session page counts and durations")
        first_row = st.columns(3)
        administrative = first_row[0].number_input("Administrative", min_value=0, value=None, step=1, format="%d")
        informational = first_row[1].number_input("Informational", min_value=0, value=None, step=1, format="%d")
        product_related = first_row[2].number_input("ProductRelated", min_value=0, value=None, step=1, format="%d")

        second_row = st.columns(3)
        product_related_duration = second_row[0].number_input(
            "ProductRelated_Duration", min_value=0.0, value=None, step=0.1
        )
        administrative_duration = second_row[1].number_input(
            "Administrative_Duration", min_value=0.0, value=None, step=0.1
        )
        informational_duration = second_row[2].number_input(
            "Informational_Duration", min_value=0.0, value=None, step=0.1
        )

        st.write("Rates and categorical session values")
        third_row = st.columns(3)
        bounce_rates = third_row[0].number_input("BounceRates", min_value=0.0, max_value=1.0, value=None, step=0.01)
        exit_rates = third_row[1].number_input("ExitRates", min_value=0.0, max_value=1.0, value=None, step=0.01)
        special_day = third_row[2].number_input("SpecialDay", min_value=0.0, max_value=1.0, value=None, step=0.01)

        fourth_row = st.columns(3)
        visitor_type = fourth_row[0].selectbox("VisitorType", visitor_options, index=None, placeholder="Select a visitor type")
        month = fourth_row[1].selectbox("Month", month_order, index=None, placeholder="Select a month")
        traffic_type = fourth_row[2].selectbox("TrafficType", traffic_options, index=None, placeholder="Select traffic type")
        weekend = st.selectbox("Weekend", [True, False], index=None, format_func=lambda value: "Yes" if value else "No", placeholder="Select Yes or No")

        submitted = st.form_submit_button("Predict Purchase")

    if not submitted:
        return

    raw_features: dict[str, object | None] = {
        "Administrative": administrative,
        "Informational": informational,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "VisitorType": visitor_type,
        "Weekend": weekend,
        "Month": month,
        "Administrative_Duration": administrative_duration,
        "Informational_Duration": informational_duration,
        "TrafficType": traffic_type,
        "SpecialDay": special_day,
    }
    missing = [feature for feature in agent_tools.PREDICTION_FEATURES if raw_features[feature] is None]
    if missing:
        st.error("Please provide every required feature before running inference: " + ", ".join(missing))
        return

    features = {feature: value for feature, value in raw_features.items() if value is not None}
    try:
        model_functions.validate_input(features)
        result = model_functions.predict_purchase(features)
    except (TypeError, ValueError, FileNotFoundError, RuntimeError) as error:
        st.error(f"The provided values are invalid: {error}")
        return

    st.subheader("Prediction result")
    result_columns = st.columns(4)
    result_columns[0].metric("Predicted class", "Purchase" if result["prediction"] else "No purchase")
    result_columns[1].metric("Prediction label", result["prediction_label"])
    result_columns[2].metric("Purchase score", f"{result['purchase_score']:.3f}")
    result_columns[3].metric("Decision threshold", f"{result['decision_threshold']:.2f}")
    st.info("Purchase score is an uncalibrated model score, not a guaranteed purchase probability.")


def main() -> None:
    st.set_page_config(page_title="Smart Shopping Assistant", page_icon="S", layout="wide")
    with st.sidebar:
        st.markdown("## Smart Shopping Assistant")
        st.caption("Local AI + Random Forest")
        st.divider()
        st.markdown("**Navigation**")
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown("**System status**")
        st.caption("Saved model")
        st.write(model_functions.MODEL_PATH.name)
        st.caption("Selected local LLM")
        st.write(MODEL)
        st.caption("Ollama API")
        st.success(f"Configured locally at {OLLAMA_HOST}")
        st.caption("Connection is checked when the AI Assistant is used.")

    if page == "Dashboard":
        _show_dashboard()
    elif page == "AI Assistant":
        _show_ai_assistant()
    else:
        _show_purchase_prediction()


if __name__ == "__main__":
    main()
