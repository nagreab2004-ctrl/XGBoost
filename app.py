import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

with open(Path(__file__).with_name("XGBoost.pkl"), "rb") as f:
    model = pickle.load(f)

COLUMNS = list(model.feature_names_in_)

# Change these to what 0 and 1 mean in your training data
LABELS = {0: "Class 0", 1: "Class 1"}

# (column, label, starting value); "yesno" fields become dropdowns
GROUPS = {
    "Person": [
        ("age", "Age", 42),
        ("bmi", "BMI", 26.7),
        ("hba1c", "HbA1c (%)", 5.46),
        ("sex_Male", "Male", "yesno"),
        ("marital_status_Married", "Married", "yesno"),
        ("smoker_Never", "Never smoked", "yesno"),
        ("alcohol_freq_Occasional", "Drinks occasionally", "yesno"),
    ],
    "Health history": [
        ("chronic_count", "Chronic conditions", 1),
        ("days_hospitalized_last_3yrs", "Days in hospital (3 years)", 4),
        ("proc_surgery_count", "Surgeries", 1),
        ("risk_score", "Risk score (0 to 1)", 0.55),
    ],
    "Plan and costs": [
        ("plan_type_PPO", "PPO plan", "yesno"),
        ("provider_quality", "Provider quality", 3.89),
        ("annual_medical_cost", "Annual medical cost", 2900),
        ("annual_premium", "Annual premium", 696),
        ("monthly_premium", "Monthly premium", 47.3),
        ("avg_claim_amount", "Average claim amount", 448),
        ("total_claims_paid", "Total claims paid", 528),
    ],
}
FIELDS = [name for group in GROUPS.values() for name, _, _ in group]


@app.route("/")
def home():
    return render_template("index.html", groups=GROUPS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    row = dict.fromkeys(COLUMNS, 0.0)  # unused columns do not affect the result
    row["person_id"] = 52250  # an ID the model happens to split on
    try:
        for name in FIELDS:
            row[name] = float(data[name])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill every field with a number."), 400

    proba = model.predict_proba(pd.DataFrame([row], columns=COLUMNS))[0]
    label = int(proba[1] >= 0.5)
    return jsonify(label=LABELS[label], probability=round(float(proba[1]) * 100, 1))


if __name__ == "__main__":
    app.run(debug=True)
