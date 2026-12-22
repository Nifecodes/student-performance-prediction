from flask import Flask, jsonify, request, render_template
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
import pandas as pd
import os
import joblib

# Reuse the functions from your existing file
from student_performance import generate_sample_data, preprocess_data

app = Flask(__name__)

# ---------- Train once and persist reusable model assets ----------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "student_performance.joblib")

if os.path.exists(MODEL_PATH):
    bundle = joblib.load(MODEL_PATH)
    df = bundle["data"]
    X = bundle["features"]
    y_clf = bundle["pass_fail"]
    y_reg = bundle["final_grade"]
    y_category = bundle["grade_category"]
    feature_cols = bundle["feature_cols"]
    encoders = bundle["encoders"]
    scaler = bundle["scaler"]
    clf = bundle["classifier"]
    reg = bundle["regressor"]
    category_clf = bundle["category_classifier"]
    MODEL_INFO = bundle["model_info"]
else:
    df = generate_sample_data(1000)
    X, y_clf, feature_cols, encoders = preprocess_data(df, target_type="classification")
    _, y_reg, _, _ = preprocess_data(df, target_type="regression")
    _, y_category, _, _ = preprocess_data(df, target_type="category")

    X_train, X_test, yc_train, yc_test = train_test_split(
        X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    _, _, yr_train, yr_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    X_category_train, X_category_test, y_category_train, y_category_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42, stratify=y_category
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_s, yc_train)
    reg = RandomForestRegressor(n_estimators=100, random_state=42).fit(
        scaler.transform(X.iloc[yr_train.index]), y_reg.iloc[yr_train.index]
    )
    category_clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(
        scaler.transform(X_category_train), y_category_train
    )

    X_category_test_s = scaler.transform(X_category_test)
    category_accuracy = accuracy_score(
        y_category_test, category_clf.predict(X_category_test_s)
    )

    MODEL_INFO = {
        "accuracy": round(accuracy_score(yc_test, clf.predict(X_test_s)) * 100, 1),
        "r2": round(r2_score(y_reg.iloc[yr_test.index], reg.predict(scaler.transform(X.iloc[yr_test.index]))), 3),
        "category_accuracy": round(category_accuracy * 100, 1),
        "samples": len(df),
        "importance": sorted(
            [{"feature": f, "value": round(float(v), 4)}
             for f, v in zip(feature_cols, clf.feature_importances_)],
            key=lambda d: d["value"], reverse=True,
        ),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({
        "data": df,
        "features": X,
        "pass_fail": y_clf,
        "final_grade": y_reg,
        "grade_category": y_category,
        "feature_cols": feature_cols,
        "encoders": encoders,
        "scaler": scaler,
        "classifier": clf,
        "regressor": reg,
        "category_classifier": category_clf,
        "model_info": MODEL_INFO,
    }, MODEL_PATH)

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

    pass_index = list(clf.classes_).index(1)
    pass_prob = float(clf.predict_proba(scaled)[0][pass_index])
    grade = float(min(max(reg.predict(scaled)[0], 0), 100))
    category = str(category_clf.predict(scaled)[0])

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
        "category": category,
        "risk": risk,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)