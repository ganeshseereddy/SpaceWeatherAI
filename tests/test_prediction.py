from archive_v1.predict import Predictor

predictor = Predictor()

result = predictor.predict(
    "data/processed/feature_engineered_data.csv"
)

print(result.head())

result.to_csv(
    "data/processed/predictions.csv",
    index=False
)

print("Prediction Successful!")