# 🌌 SpaceWeatherAI

## AI-Based Space Weather Forecasting using Deep Learning

SpaceWeatherAI is a deep learning-based space weather forecasting project designed to predict future **Geomagnetic Kp Index** values using historical space weather observations.

The current system uses a **Multi-Horizon LSTM (Long Short-Term Memory)** model and provides predictions through an interactive **Streamlit dashboard**.

---

## 🎯 Project Objective

Space weather events caused by solar activity can disturb Earth's magnetic environment and affect:

- 🛰️ Satellite operations
- 📡 Radio communication
- 📍 GPS and navigation systems
- ⚡ Power grid infrastructure
- ✈️ Aviation and space missions

The objective of this project is to use historical space weather parameters to forecast future geomagnetic activity and provide an easy-to-use AI forecasting interface.

---

# 🔬 What Are We Predicting?

The primary prediction target is:

> **Geomagnetic Kp Index**

The model currently predicts the future Kp Index at four forecast horizons:

| Forecast Horizon | Prediction |
|---|---|
| 30 Minutes | Future Kp |
| 45 Minutes | Future Kp |
| 6 Hours | Future Kp |
| 12 Hours | Future Kp |

Kp is a global indicator of disturbances in Earth's magnetic field.

---

# 🛰️ Data Sources

The project combines multiple space weather datasets.

### OMNI / Space Weather Data

Used for parameters such as:

- Solar Wind Speed
- IMF Bz (GSM)
- Dst
- Kp
- AE
- Other space weather measurements

### GOES

Used for:

- Electron Flux
- Energy channel information
- Satellite observations

### Solar Flare Data

Used to identify solar flare occurrence and incorporate solar activity information into the combined dataset.

---

# 🧠 Machine Learning Pipeline

The project follows the following pipeline:

```text
Raw Space Weather Data
        │
        ▼
Data Collection
        │
        ▼
Data Preprocessing
        │
        ▼
Dataset Fusion
        │
        ▼
Feature Engineering
        │
        ├── Time Features
        ├── Lag Features
        ├── Rolling Mean
        └── Rolling Standard Deviation
        │
        ▼
Target Generation
        │
        ├── 30 Minute Target
        ├── 45 Minute Target
        ├── 6 Hour Target
        └── 12 Hour Target
        │
        ▼
Feature Scaling
        │
        ▼
Sequence Generation
        │
        ▼
LSTM Model
        │
        ▼
Multi-Horizon Kp Prediction
        │
        ▼
Evaluation
        │
        ▼
Streamlit Dashboard
