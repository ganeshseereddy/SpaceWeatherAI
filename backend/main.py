from fastapi import FastAPI, UploadFile, File
import os

from archive_v1.predict import Predictor

app = FastAPI(
    title="SpaceWeatherAI API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {"message": "Welcome to SpaceWeatherAI"}


@app.get("/health")
def health():
    return {"status": "Healthy"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.filename.endswith(".csv"):
        return {
            "error": "Please upload a CSV file only."
        }

    os.makedirs("uploads", exist_ok=True)

    file_path = os.path.join("uploads", file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    predictor = Predictor()

    result = predictor.predict(file_path)

    output_path = os.path.join("uploads", "predictions.csv")

    result.to_csv(output_path, index=False)

    return {
        "message": "Prediction Completed",
        "rows": len(result),
        "output_file": output_path
    }