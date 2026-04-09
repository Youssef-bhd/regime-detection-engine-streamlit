import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

BASE_URL = "https://mvp-regime-detection-engine-499158301097.europe-west1.run.app"
AVAILABLE_MODELS_URL = f"{BASE_URL}/available_models"
PREDICT_URL = f"{BASE_URL}/predict"

REGIME_DISPLAY = {
    "low_vol": "Low Vol",
    "interm_vol": "Intermediate Vol",
    "high_vol": "High Vol",
    "unknown": "Unknown",
}

REGIME_COLORS = {
    "low_vol": "#2E8B57",
    "interm_vol": "#F4A261",
    "high_vol": "#D62828",
    "unknown": "#808080",
}

# Only used for sidebar display
SIDEBAR_LABEL_REMAP = {
    "high_vol": "low_vol",
    "interm_vol": "interm_vol",
    "low_vol": "high_vol",
}

st.set_page_config(
    page_title="Regime Detection Engine",
    page_icon="📈",
    layout="wide",
)


def remap_sidebar_label(label: str) -> str:
    return SIDEBAR_LABEL_REMAP.get(label, label)


@st.cache_data(show_spinner=False)
def get_available_models() -> dict:
    response = requests.get(AVAILABLE_MODELS_URL, timeout=10)
    response.raise_for_status()
    return response.json()


def get_single_prediction(model_selection: str, date_pred: str):
    return requests.get(
        PREDICT_URL,
        params={
            "model_selection": model_selection,
            "date_pred": date_pred,
        },
        timeout=15,
    )


def get_range_prediction(model_selection: str, date_start: str, date_end: str):
    return requests.get(
        PREDICT_URL,
        params={
            "model_selection": model_selection,
            "date_start": date_start,
            "date_end": date_end,
        },
        timeout=15,
    )


def create_single_date_chart(
    history_df: pd.DataFrame,
    selected_date: pd.Timestamp,
    regime_label: str,
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history_df["prediction_date"],
            y=history_df["vix_level"],
            mode="lines",
            name="VIX",
            line=dict(color="black", width=2),
        )
    )

    selected_row = history_df.loc[history_df["prediction_date"] == selected_date].iloc[0]

    fig.add_trace(
        go.Scatter(
            x=[selected_row["prediction_date"]],
            y=[selected_row["vix_level"]],
            mode="markers",
            name=f"Predicted regime: {REGIME_DISPLAY.get(regime_label, regime_label)}",
            marker=dict(
                size=14,
                color=REGIME_COLORS.get(regime_label, "#808080"),
                line=dict(color="black", width=1),
            ),
        )
    )

    fig.add_vline(
        x=selected_date,
        line_width=2,
        line_dash="dash",
        line_color="gray",
    )

    fig.update_layout(
        title="VIX 30 Days Before and After Selected Date",
        xaxis_title="Date",
        yaxis_title="VIX Level",
        legend_title="Legend",
    )

    return fig


def create_range_chart(history_df: pd.DataFrame) -> go.Figure:
    regime_to_numeric = {
        "low_vol": 0,
        "interm_vol": 1,
        "high_vol": 2,
    }

    history_df = history_df.copy()
    history_df["regime_numeric"] = history_df["regime_label"].map(regime_to_numeric)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("VIX Evolution", "Regime Evolution"),
    )

    fig.add_trace(
        go.Scatter(
            x=history_df["prediction_date"],
            y=history_df["vix_level"],
            mode="lines",
            name="VIX",
            line=dict(color="black", width=2),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=history_df["prediction_date"],
            y=history_df["regime_numeric"],
            mode="lines",
            name="Regime",
            line=dict(color="#1f77b4", width=2, shape="hv"),
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="VIX Level", row=1, col=1)
    fig.update_yaxes(
        title_text="Regime",
        tickmode="array",
        tickvals=[0, 1, 2],
        ticktext=["Low Vol", "Intermediate Vol", "High Vol"],
        row=2,
        col=1,
    )

    fig.update_layout(
        height=700,
        title="Market Regime and VIX Over Selected Range",
        showlegend=False,
        xaxis2_title="Date",
    )

    return fig


st.title("Regime Detection Engine")

st.markdown(
    """
    This application displays model-based regime predictions and VIX evolution
    using the deployed backend API.
    """
)

try:
    available_models = get_available_models()
    model_names = list(available_models.keys())
except requests.RequestException as e:
    st.error(f"Unable to load available models: {e}")
    st.stop()

st.sidebar.header("Model Configuration")

selected_model = st.sidebar.selectbox("Model selection", model_names)

model_info = available_models[selected_model]
label_mapping = model_info.get("label_mapping", {})
date_min = pd.to_datetime(model_info["date_min"]).date()
date_max = pd.to_datetime(model_info["date_max"]).date()

display_label_mapping = {
    key: remap_sidebar_label(value) for key, value in label_mapping.items()
}

st.sidebar.markdown("### Model info")
st.sidebar.write(f"**Description:** {model_info['description']}")
st.sidebar.write(f"**Available dates:** {model_info['date_min']} to {model_info['date_max']}")
st.sidebar.write("**Label mapping:**")
st.sidebar.json(display_label_mapping)

mode = st.radio("Select mode", ["Single date", "Date range"], horizontal=True)

if mode == "Single date":
    with st.form("single_date_form"):
        selected_date = st.date_input(
            "Prediction date",
            value=date_min,
            min_value=date_min,
            max_value=date_max,
        )
        submitted = st.form_submit_button("Predict")

    if submitted:
        selected_date_ts = pd.Timestamp(selected_date)
        selected_date_str = selected_date_ts.strftime("%Y-%m-%d")

        response = get_single_prediction(selected_model, selected_date_str)

        if response.status_code == 400:
            st.error(response.json().get("detail", "No matching data found for this date."))
        else:
            response.raise_for_status()
            data = response.json()

            prediction_df = pd.DataFrame(data["prediction_output"])
            prediction_df["prediction_date"] = pd.to_datetime(prediction_df["prediction_date"])

            row = prediction_df.iloc[0]
            display_regime_label = row["regime_label"]

            st.subheader("Market Regime Prediction")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Predicted regime", REGIME_DISPLAY.get(display_regime_label, display_regime_label))

            with col2:
                st.metric("Prediction date", row["prediction_date"].strftime("%Y-%m-%d"))

            with col3:
                st.metric("Model name", data["model_name"])

            with col4:
                st.metric("VIX", round(float(row["vix_level"]), 2))

            window_start = (selected_date_ts - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            window_end = (selected_date_ts + pd.Timedelta(days=30)).strftime("%Y-%m-%d")

            history_response = get_range_prediction(selected_model, window_start, window_end)

            if history_response.status_code == 200:
                history_data = history_response.json()
                history_df = pd.DataFrame(history_data["prediction_output"])
                history_df["prediction_date"] = pd.to_datetime(history_df["prediction_date"])

                if not history_df.empty and (history_df["prediction_date"] == selected_date_ts).any():
                    st.subheader("VIX Around Selected Date")
                    st.plotly_chart(
                        create_single_date_chart(history_df, selected_date_ts, display_regime_label),
                        use_container_width=True,
                    )
                else:
                    st.warning("No surrounding history available for the selected date.")
            else:
                st.warning("Unable to load VIX history around the selected date.")

            with st.expander("Raw API payload"):
                st.json(data)

else:
    default_end = min(
        pd.Timestamp(date_max),
        pd.Timestamp(date_min) + pd.Timedelta(days=30)
    ).date()

    with st.form("date_range_form"):
        col_start, col_end = st.columns(2)

        with col_start:
            start_date = st.date_input(
                "Start date",
                value=date_min,
                min_value=date_min,
                max_value=date_max,
                key="start_date",
            )

        with col_end:
            end_date = st.date_input(
                "End date",
                value=default_end,
                min_value=date_min,
                max_value=date_max,
                key="end_date",
            )

        submitted = st.form_submit_button("Predict")

    if submitted:
        if start_date > end_date:
            st.error("Start date must be earlier than or equal to end date.")
        else:
            response = get_range_prediction(
                selected_model,
                pd.Timestamp(start_date).strftime("%Y-%m-%d"),
                pd.Timestamp(end_date).strftime("%Y-%m-%d"),
            )

            if response.status_code == 400:
                st.error(response.json().get("detail", "No matching data found for this range."))
            else:
                response.raise_for_status()
                data = response.json()

                history_df = pd.DataFrame(data["prediction_output"])
                history_df["prediction_date"] = pd.to_datetime(history_df["prediction_date"])

                st.subheader("Range Analysis")

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Start date", pd.Timestamp(start_date).strftime("%Y-%m-%d"))

                with col2:
                    st.metric("End date", pd.Timestamp(end_date).strftime("%Y-%m-%d"))

                with col3:
                    st.metric("Observations", len(history_df))

                with col4:
                    st.metric("Unique regimes", history_df["regime_label"].nunique())

                st.write("Regime counts:", history_df["regime_label"].value_counts().to_dict())

                st.plotly_chart(create_range_chart(history_df), use_container_width=True)

                with st.expander("Raw API payload"):
                    st.json(data)

                with st.expander("Debug sample"):
                    st.write(history_df["regime_label"].value_counts())
                    st.dataframe(history_df[["prediction_date", "regime_label", "vix_level"]].head(20))
