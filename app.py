from flask import Flask, jsonify, request, render_template
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
import pandas as pd

# Reuse the functions from your existing file
from student_performance import generate_sample_data, preprocess_data

app = Flask(__name__)

# ---------- Train models once, when the server starts ----------
df = generate_sample_data(1000)
X, y_clf, feature_cols, encoders = preprocess_data(df, target_type="classification")
_, y_reg, _, _ = preprocess_data(df, target_type="regression")

X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
    X, y_clf, y_reg, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_s, yc_train)
reg = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train_s, yr_train)

MODEL_INFO = {
    "accuracy": round(accuracy_score(yc_test, clf.predict(X_test_s)) * 100, 1),
    "r2": round(r2_score(yr_test, reg.predict(X_test_s)), 3),
    "samples": len(df),
    "importance": sorted(
        [{"feature": f, "value": round(float(v), 4)}
         for f, v in zip(feature_cols, clf.feature_importances_)],
        key=lambda d: d["value"], reverse=True,
    ),
}

# ---------- Helpers ----------
NUMERIC_RANGES = {
    "age": (10, 60),
    "study_hours_per_week": (0, 100),
    "attendance_percentage": (0, 100),
    "previous_grade": (0, 100),
    "assignments_completed": (0, 20),
    "participation_score": (0, 10),
}
CATEGORICAL = ["gender", "parental_education", "internet_access", "family_support"]


def letter_grade(score):
    if score > 80: return "A"
    if score > 70: return "B"
    if score > 60: return "C"
    if score > 50: return "D"
    return "F"


# ---------- Routes ----------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/model-info")
def model_info():
    return jsonify(MODEL_INFO)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    row = {}

    # Validate numeric inputs
    for field, (lo, hi) in NUMERIC_RANGES.items():
        try:
            value = float(data[field])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": f"Please enter a valid number for '{field}'."}), 400
        if not lo <= value <= hi:
            return jsonify({"error": f"'{field}' must be between {lo} and {hi}."}), 400
        row[field] = value

    # Encode categorical inputs with the encoders from your preprocessing
    for field in CATEGORICAL:
        value = data.get(field)
        if value not in encoders[field].classes_:
            return jsonify({"error": f"Invalid value for '{field}'."}), 400
        row[field + "_encoded"] = int(encoders[field].transform([value])[0])

    features = pd.DataFrame([row])[feature_cols]
    scaled = scaler.transform(features)

    pass_prob = float(clf.predict_proba(scaled)[0][1])  # class 1 = "Pass"
    grade = float(min(max(reg.predict(scaled)[0], 0), 100))

    if pass_prob >= 0.75:
        risk = "Low"
    elif pass_prob >= 0.45:
        risk = "Medium"
    else:
        risk = "High"

    return jsonify({
        "will_pass": pass_prob >= 0.5,
        "pass_probability": round(pass_prob * 100, 1),
        "predicted_grade": round(grade, 1),
        "letter": letter_grade(grade),
        "risk": risk,
    })


if __name__ == "__main__":
    app.run(debug=True)