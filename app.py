from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request


warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rf_model.pkl"
ENCODING_PATH = BASE_DIR / "feature_encodings.json"

FEATURES = [
    "Vehicle_Model",
    "Category",
    "Max_Range_km",
    "Battery_Capacity_kWh",
    "Vehicle_Weight_kg",
    "Motor_Spec_kW",
    "Battery_Percentage",
    "Battery_Health_Percentage",
    "Passenger_Count",
    "Total_Load_Weight_kg",
    "Road_Type",
    "Odometer_km",
    "Charge_Cycle_Count",
    "Weather",
]

CATEGORICAL_FEATURES = {"Vehicle_Model", "Category", "Road_Type", "Weather"}


def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def load_encodings() -> dict[str, dict[str, int]]:
    if not ENCODING_PATH.exists():
        return {}

    with open(ENCODING_PATH, "r", encoding="utf-8") as encoding_file:
        payload = json.load(encoding_file)

    return {str(key): {str(inner_key): int(inner_value) for inner_key, inner_value in value.items()} for key, value in payload.items()}


model = load_model()
feature_encodings = load_encodings()


def coerce_feature(column: str, value):
    if pd.isna(value):
        raise ValueError(f"Missing value for '{column}'")

    if column in CATEGORICAL_FEATURES:
        if isinstance(value, (int, float)):
            return float(value)

        encoding_map = feature_encodings.get(column)
        if not encoding_map:
            raise ValueError(
                f"'{column}' must be sent as its encoded numeric value unless feature_encodings.json is provided"
            )

        lookup_key = str(value)
        if lookup_key not in encoding_map:
            raise ValueError(f"Unknown category '{value}' for '{column}'")

        return float(encoding_map[lookup_key])

    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{column}' must be numeric") from exc


def payload_to_frame(payload) -> pd.DataFrame:
    if isinstance(payload, dict) and "inputs" in payload:
        payload = payload["inputs"]

    if isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Request body must be a JSON object or a list of objects")

    rows = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each input row must be a JSON object")

        missing = [field for field in FEATURES if field not in record]
        if missing:
            raise ValueError(f"Missing required fields: {', '.join(missing)}")

        rows.append({field: coerce_feature(field, record[field]) for field in FEATURES})

    return pd.DataFrame(rows, columns=FEATURES)


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return jsonify(
            {
                "message": "EV fleet range prediction API",
                "endpoints": ["/health", "/predict"],
                "expected_features": FEATURES,
                "categorical_features": sorted(CATEGORICAL_FEATURES),
                "encoding_file_present": bool(feature_encodings),
                "categorical_conversion": "enabled only when feature_encodings.json contains the training-time category mapping",
            }
        )

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": model is not None,
                "feature_count": len(FEATURES),
            }
        )

    @app.post("/predict")
    def predict():
        try:
            payload = request.get_json(force=True)
            input_frame = payload_to_frame(payload)
            predictions = model.predict(input_frame)

            response = {
                "predictions": [float(prediction) for prediction in predictions],
                "count": len(predictions),
            }

            if len(predictions) == 1:
                response["prediction"] = float(predictions[0])

            return jsonify(response)

        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)