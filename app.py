import streamlit as st
import pandas as pd
from joblib import load

# ---------------------------------------
# Load the trained pipeline
# ---------------------------------------
pipeline = load("machine_failure_pipeline.joblib")

# ---------------------------------------
# Page Configuration
# ---------------------------------------
st.set_page_config(
    page_title="Machine Failure Prediction",
    page_icon="⚙️",
    layout="centered"
)

# ---------------------------------------
# Title
# ---------------------------------------
st.title("⚙️ Machine Failure Prediction")

st.markdown(
    """
Enter the machine details below and click **Predict** to check whether
the machine is likely to fail.
"""
)

st.divider()

# ---------------------------------------
# Input Fields
# ---------------------------------------

machine_type = st.selectbox(
    "Machine Type",
    ["L", "M", "H"],
    index=1
)

air_temp = st.number_input(
    "Air Temperature [K]",
    min_value=250.0,
    max_value=400.0,
    value=297.4,
    step=0.1,
    format="%.1f"
)

process_temp = st.number_input(
    "Process Temperature [K]",
    min_value=250.0,
    max_value=400.0,
    value=309.3,
    step=0.1,
    format="%.1f"
)

rot_speed = st.number_input(
    "Rotational Speed [rpm]",
    min_value=0,
    value=1564,
    step=1
)

torque = st.number_input(
    "Torque [Nm]",
    min_value=0.0,
    value=36.0,
    step=0.1,
    format="%.1f"
)

tool_wear = st.number_input(
    "Tool Wear [min]",
    min_value=0,
    value=126,
    step=1
)

st.divider()

# ---------------------------------------
# Prediction Button
# ---------------------------------------

if st.button("🔍 Predict", use_container_width=True):

    # Create dataframe exactly as during training
    input_df = pd.DataFrame({
        "Type": [machine_type],
        "Air temperature [K]": [air_temp],
        "Process temperature [K]": [process_temp],
        "Rotational speed [rpm]": [rot_speed],
        "Torque [Nm]": [torque],
        "Tool wear [min]": [tool_wear]
    })

    # Make prediction
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0]

    # ---------------------------------------
    # Prediction Result
    # ---------------------------------------

    st.subheader("Prediction Result")

    if prediction == 0:
        st.success("✅ **No Machine Failure Predicted**")
    else:
        st.error("⚠️ **Machine Failure Predicted**")

    # ---------------------------------------
    # Confidence Scores
    # ---------------------------------------

    st.subheader("Prediction Confidence")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="No Failure",
            value=f"{probability[0] * 100:.2f}%"
        )

    with col2:
        st.metric(
            label="Failure",
            value=f"{probability[1] * 100:.2f}%"
        )

    # ---------------------------------------
    # Input Summary
    # ---------------------------------------

    st.subheader("Input Summary")

    st.dataframe(
        input_df,
        use_container_width=True
    )