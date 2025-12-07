from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

# Load trained model
model = joblib.load("titanic_rf_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return jsonify({"message": "Titanic Survival Prediction API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Convert input into DataFrame
        input_df = pd.DataFrame([data])

        # Predict
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0][1]

        result = {
            "survived": int(prediction),
            "survival_probability": round(float(proba), 3)
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
