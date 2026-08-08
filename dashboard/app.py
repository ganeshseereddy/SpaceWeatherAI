import streamlit as st
import pandas as pd
import requests
import plotly.express as px

st.set_page_config(
    page_title="SpaceWeatherAI",
    page_icon="🛰️",
    layout="wide"
)

# ---------- CSS ----------
st.markdown("""
<style>

.main{
    background-color:#07111f;
}

h1,h2,h3{
    color:white;
}

.metric{
    background:#12243b;
    padding:15px;
    border-radius:10px;
    text-align:center;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ---------- Header ----------

st.title("🛰️ SpaceWeatherAI")
st.caption("ISRO Space Weather Forecasting System")

st.divider()

# ---------- Sidebar ----------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select",
    [
        "Dashboard",
        "Prediction",
        "About"
    ]
)

# =====================================================

if page == "Dashboard":

    st.header("Mission Overview")

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.metric(
            "Solar Wind",
            "450 km/s"
        )

    with c2:
        st.metric(
            "KP Index",
            "4.2"
        )

    with c3:
        st.metric(
            "DST Index",
            "-35"
        )

    with c4:
        st.metric(
            "Radiation",
            "Moderate"
        )

    st.info("Upload a dataset from the Prediction page.")

# =====================================================

elif page == "Prediction":

    st.header("Run Prediction")

    uploaded_file = st.file_uploader(
        "Choose CSV",
        type="csv"
    )

    if uploaded_file:

        st.success("CSV Uploaded")

        if st.button("Predict"):

            with st.spinner("Running AI Model..."):

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "text/csv"
                    )
                }

                response = requests.post(
                    "http://127.0.0.1:8000/predict",
                    files=files
                )

            if response.status_code == 200:

                st.success("Prediction Completed")

                df = pd.read_csv(
                    "uploads/predictions.csv"
                )

                st.dataframe(df)

                if "Predicted_30min" in df.columns:

                    fig = px.line(
                        df,
                        y="Predicted_30min",
                        title="Predicted Electron Flux"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    csv = df.to_csv(
                        index=False
                    ).encode()

                    st.download_button(
                        "Download Predictions",
                        csv,
                        "predictions.csv",
                        "text/csv"
                    )

            else:

                st.error(response.text)

# =====================================================

else:

    st.header("About Project")

    st.write("""
This project predicts the energetic particle radiation
environment around geostationary satellites using
Artificial Intelligence.

Developed for the ISRO Hackathon.

Technology Stack

- Python
- PyTorch
- FastAPI
- Streamlit
- Plotly
- Pandas
""")