"""LAB 12: Flask page that uses the saved model from Lab 11."""
from pathlib import Path
from flask import Flask, request, render_template_string
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model_lab11.joblib"
model = joblib.load(MODEL_PATH)

app = Flask(__name__)

HTML = """
<!doctype html>
<html><head><title>Titanic Survival Predictor - Lab 12</title>
<style>
body{font-family:Arial;max-width:760px;margin:35px auto;padding:20px;background:#f5f6fa}
.card{background:white;padding:25px;border-radius:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
label{font-weight:bold} input,select{width:100%;padding:10px;margin-top:6px;box-sizing:border-box}
button{margin-top:18px;padding:12px 22px;background:#243b68;color:white;border:0;border-radius:6px}
.result{padding:14px;margin-top:18px;background:#e8f2ff;border-radius:8px}
.error{background:#ffe8e8}
</style></head><body><div class="card">
<h2>Titanic Survival Prediction</h2><p>Enter passenger details and click Predict.</p>
<form method="post"><div class="grid">
<div><label>Passenger Class</label><select name="Pclass"><option value="1">1</option><option value="2">2</option><option value="3" selected>3</option></select></div>
<div><label>Sex</label><select name="Sex"><option>female</option><option>male</option></select></div>
<div><label>Age</label><input name="Age" type="number" step="0.1" min="0" max="100" required></div>
<div><label>Siblings/Spouses</label><input name="SibSp" type="number" min="0" max="20" value="0" required></div>
<div><label>Parents/Children</label><input name="Parch" type="number" min="0" max="20" value="0" required></div>
<div><label>Fare</label><input name="Fare" type="number" step="0.01" min="0" value="10" required></div>
<div><label>Embarked</label><select name="Embarked"><option value="S">S</option><option value="C">C</option><option value="Q">Q</option></select></div>
</div><button type="submit">Predict</button></form>
{% if result %}<div class="result"><b>Prediction:</b> {{ result }}</div>{% endif %}
{% if error %}<div class="result error"><b>Input error:</b> {{ error }}</div>{% endif %}
</div></body></html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {
                "Pclass": int(request.form["Pclass"]),
                "Sex": request.form["Sex"],
                "Age": float(request.form["Age"]),
                "SibSp": int(request.form["SibSp"]),
                "Parch": int(request.form["Parch"]),
                "Fare": float(request.form["Fare"]),
                "Embarked": request.form["Embarked"]
            }
            if row["Pclass"] not in [1, 2, 3]:
                raise ValueError("Passenger class must be 1, 2, or 3.")
            if row["Age"] < 0 or row["Fare"] < 0 or row["SibSp"] < 0 or row["Parch"] < 0:
                raise ValueError("Age, fare and family counts cannot be negative.")
            prediction = int(model.predict(pd.DataFrame([row]))[0])
            result = "Likely survived (1)" if prediction == 1 else "Likely did not survive (0)"
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc) or "Please enter valid values in every field."
    return render_template_string(HTML, result=result, error=error)

if __name__ == "__main__":
    app.run(debug=True)
