# EV Fleet Prediction API

This project serves the saved random forest model in `rf_model.pkl` through a Flask API.

## Endpoints

- `GET /health` returns a basic service check.
- `POST /predict` returns one or more remaining-range predictions.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Render deployment

Use the following start command on Render:

```bash
gunicorn app:app
```

## Request format

Send a JSON object with these 14 fields:

- `Vehicle_Model`
- `Category`
- `Max_Range_km`
- `Battery_Capacity_kWh`
- `Vehicle_Weight_kg`
- `Motor_Spec_kW`
- `Battery_Percentage`
- `Battery_Health_Percentage`
- `Passenger_Count`
- `Total_Load_Weight_kg`
- `Road_Type`
- `Odometer_km`
- `Charge_Cycle_Count`
- `Weather`

Example:

```json
{
  "Vehicle_Model": 0,
  "Category": 0,
  "Max_Range_km": 250,
  "Battery_Capacity_kWh": 50,
  "Vehicle_Weight_kg": 1600,
  "Motor_Spec_kW": 75,
  "Battery_Percentage": 80,
  "Battery_Health_Percentage": 95,
  "Passenger_Count": 1,
  "Total_Load_Weight_kg": 120,
  "Road_Type": 0,
  "Odometer_km": 10000,
  "Charge_Cycle_Count": 300,
  "Weather": 0
}
```

If you want to send string values for the categorical fields, add a `feature_encodings.json` file next to `app.py` with the same encoding used during training.

Without that file, the API cannot reconstruct the category-to-number mapping from `rf_model.pkl` alone because the saved model is only the trained regressor, not the preprocessing pipeline.

The current project includes a dataset-derived `feature_encodings.json`, so the `/predict` endpoint can accept human-readable values like `Tata Tiago EV`, `Hatchback`, and `City` and convert them to the correct numeric codes before prediction.