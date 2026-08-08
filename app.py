import streamlit as st
import pandas as pd

from pipeline.predict_lstm import predict

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Space Weather AI",
    page_icon="🌌",
    layout="wide"
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🌌 Space Weather AI")

    st.markdown("---")

    st.subheader("Model")

    st.success("LSTM")

    st.markdown("---")

    st.subheader("Forecast Horizons")

    st.write("✅ 30 Minutes")
    st.write("✅ 45 Minutes")
    st.write("✅ 6 Hours")
    st.write("✅ 12 Hours")

    st.markdown("---")

    st.subheader("About")

    st.info(
        """
Deep Learning based
Space Weather Forecasting

Target:
Future Geomagnetic Kp Index
"""
    )

# =====================================================
# HEADER
# =====================================================

st.title("🌌 Space Weather Forecasting using Deep Learning")

st.markdown("""
This application predicts the future **Geomagnetic Kp Index**
using a trained **Long Short-Term Memory (LSTM)** model.

### Forecast Horizons

- ⏱️ 30 Minutes
- ⏱️ 45 Minutes
- ⏱️ 6 Hours
- ⏱️ 12 Hours
""")

st.divider()

# =====================================================
# DATASET UPLOAD
# =====================================================

st.header("📂 Upload Input Dataset")

uploaded_file = st.file_uploader(

    "Upload sample_input.csv",

    type=["csv"]

)

if uploaded_file is None:

    st.info("Please upload **sample_input.csv** to continue.")

    st.stop()

# =====================================================
# LOAD DATASET
# =====================================================

try:

    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error(f"Unable to read CSV file.\n\n{e}")

    st.stop()

st.success("✅ Dataset Loaded Successfully")

# =====================================================
# DATASET PREVIEW
# =====================================================

with st.expander("📄 Dataset Preview", expanded=False):

    st.dataframe(df)

# =====================================================
# PREPARE INPUT
# =====================================================

feature_df = df.copy()

if "datetime" in feature_df.columns:

    feature_df = feature_df.drop(columns=["datetime"])

sequence = feature_df.tail(24)

# =====================================================
# INFORMATION
# =====================================================

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Rows Used",
        sequence.shape[0]
    )

with col2:

    st.metric(
        "Input Features",
        sequence.shape[1]
    )

st.success(
    f"Sequence Shape : {sequence.shape}"
)

st.divider()

# =====================================================
# PREDICTION SECTION
# =====================================================

st.header("🚀 Generate Prediction")

st.write(
    "Click the button below to predict the future "
    "Geomagnetic Kp Index using the trained LSTM model."
)

predict_button = st.button(

    "🚀 Predict Space Weather",

    use_container_width=True

)

# =====================================================
# RUN MODEL
# =====================================================

if predict_button:

    try:

        input_sequence = sequence.values

        predictions = predict(input_sequence)

    except Exception as e:

        st.error(f"Prediction Failed\n\n{e}")

        st.stop()

    st.success("✅ Prediction Completed Successfully!")

    st.balloons()

    # ---------------------------------------------

    st.subheader("📊 Forecast Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "30 Minutes",

        f"{predictions[0]:.2f}"

    )

    col2.metric(

        "45 Minutes",

        f"{predictions[1]:.2f}"

    )

    col3.metric(

        "6 Hours",

        f"{predictions[2]:.2f}"

    )

    col4.metric(

        "12 Hours",

        f"{predictions[3]:.2f}"

    )

    st.divider()
    
    # =====================================================
    # PREDICTION TREND
    # =====================================================

    st.subheader("📈 Prediction Trend")

    chart_df = pd.DataFrame({

        "Forecast Horizon": [

            "30 Minutes",
            "45 Minutes",
            "6 Hours",
            "12 Hours"

        ],

        "Predicted Kp": [

            predictions[0],
            predictions[1],
            predictions[2],
            predictions[3]

        ]

    })

    st.line_chart(

        chart_df,

        x="Forecast Horizon",

        y="Predicted Kp"

    )

    st.divider()

    # =====================================================
    # PREDICTION SUMMARY
    # =====================================================

    st.subheader("📋 Prediction Summary")

    st.dataframe(

        chart_df,

        use_container_width=True

    )

    st.divider()

    # =====================================================
    # SPACE WEATHER STATUS
    # =====================================================

    st.subheader("🌍 Space Weather Status")

    maximum_prediction = float(predictions.max())

    if maximum_prediction < 20:

        st.success(

            "🟢 Quiet Geomagnetic Conditions"

        )

    elif maximum_prediction < 40:

        st.warning(

            "🟡 Moderate Geomagnetic Activity"

        )

    else:

        st.error(

            "🔴 Strong Geomagnetic Storm Expected"

        )

    st.divider()

    # =====================================================
    # DOWNLOAD PREDICTIONS
    # =====================================================

    csv = chart_df.to_csv(

        index=False

    )

    st.download_button(

        label="📥 Download Prediction CSV",

        data=csv,

        file_name="space_weather_prediction.csv",

        mime="text/csv",

        use_container_width=True

    )

# =====================================================
# MODEL INFORMATION
# =====================================================

st.divider()

st.header("🤖 Model Information")

left, right = st.columns(2)

with left:

    st.info("""

### LSTM Architecture

• Model : Multi-Horizon LSTM

• Input Features : 126

• Sequence Length : 24

• Hidden Units : 128

• LSTM Layers : 2

• Dropout : 0.30

• Optimizer : AdamW

• Loss Function : SmoothL1Loss

""")

with right:

    st.info("""

### Performance Metrics

• MAE : 5.576

• RMSE : 7.716

• R² Score : 0.700

• Explained Variance : 0.705

• Forecast Horizons : 4

• Device : GPU (RTX 3050)

""")

# =====================================================
# PROJECT INFORMATION
# =====================================================

st.divider()

st.header("📘 Project Overview")

st.markdown("""

**Project Title**

Space Weather Forecasting using Deep Learning

---

**Objective**

Predict the future Geomagnetic Kp Index for multiple
forecast horizons using an LSTM Deep Learning model.

---

**Forecast Horizons**

- 30 Minutes
- 45 Minutes
- 6 Hours
- 12 Hours

---

**Input Data**

- Solar Wind Speed
- IMF Bz (GSM)
- Dst Index
- AE Index
- Kp Index
- Engineered Temporal Features

""")

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "🌌 Space Weather AI | LSTM Forecasting Dashboard | Version 1.0"
)