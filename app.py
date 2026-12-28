import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Only load pickle files you trust: loading one can run code
MODEL_PATH = Path(__file__).resolve().parent / "xgboost.pkl"  # case-sensitive on Render
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name: (label, [(text shown, number sent to model)])
CHOICES = {
    "Gender": ("Gender", [("Female", 0), ("Male", 1)]),
    "smoker": ("Smoker", [("No", 0), ("Yes", 1)]),
    "region": ("Region", [("Northeast", 0), ("Northwest", 1),
                          ("Southeast", 2), ("Southwest", 3)]),
}
# name: (label, min, max, step, type)
NUMBERS = {
    "age": ("Age (years)", 18, 100, 1, int),
    "bmi": ("BMI", 10, 70, 0.01, float),
    "children": ("Number of children", 0, 10, 1, int),
}
FEATURES = list(model.feature_names_in_)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Insurance Cost Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; }
  body { font-family: system-ui, sans-serif; min-height: 100vh; padding: 32px 16px;
         background: linear-gradient(135deg, #065f46, #1e40af); color: #1f2937; }
  .card { max-width: 720px; margin: auto; background: #fff; border-radius: 20px;
          overflow: hidden; box-shadow: 0 20px 50px rgba(0,0,0,.3); }
  header { padding: 28px; background: #ecfdf5; text-align: center; }
  header p { margin-top: 6px; color: #4b5563; }
  form { padding: 28px; display: grid; gap: 18px;
         grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
  label { display: block; font-size: 14px; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 12px; font-size: 16px; border: 1px solid #d1d5db;
                  border-radius: 10px; background: #fff; }
  input:focus, select:focus { outline: 3px solid #a7f3d0; border-color: #047857; }
  button { grid-column: 1 / -1; padding: 14px; font-size: 17px; font-weight: 700; border: 0;
           border-radius: 10px; background: #047857; color: #fff; cursor: pointer; }
  button:hover { background: #065f46; }
  .box { margin: 0 28px 28px; padding: 20px; border-radius: 12px; text-align: center; }
  .result { background: #eff6ff; color: #1e40af; }
  .result strong { display: block; font-size: 34px; margin-top: 6px; }
  .error { background: #fef2f2; color: #991b1b; }
  footer { padding: 0 28px 24px; font-size: 13px; color: #6b7280; text-align: center; }
</style>
</head>
<body>
<main class="card">
  <header>
    <h1>&#128176; Insurance Cost Predictor</h1>
    <p>Enter your details to estimate medical insurance charges.</p>
  </header>
  <form method="post">
    {% for name in features %}
    <div>
      {% if name in choices %}
      <label for="{{ name }}">{{ choices[name][0] }}</label>
      <select id="{{ name }}" name="{{ name }}" required>
        <option value="">Select</option>
        {% for text, code in choices[name][1] %}
        <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
        {% endfor %}
      </select>
      {% else %}
      {% set label, low, high, step, kind = numbers[name] %}
      <label for="{{ name }}">{{ label }}</label>
      <input id="{{ name }}" name="{{ name }}" type="number" required
             min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ values.get(name, '') }}">
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit">Predict cost</button>
  </form>
  {% if error %}<div class="box error">{{ error }}</div>{% endif %}
  {% if result is not none %}
  <div class="box result">Estimated insurance charges<strong>${{ "{:,.2f}".format(result) }}</strong></div>
  {% endif %}
  <footer>This is a model estimate, not an insurance quote.</footer>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        try:
            row = {}
            for name in FEATURES:
                raw = request.form[name]
                if name in CHOICES:
                    value = int(raw)
                    valid = value in [code for _, code in CHOICES[name][1]]
                else:
                    _, low, high, _, kind = NUMBERS[name]
                    value = kind(raw)
                    valid = math.isfinite(value) and low <= value <= high
                if not valid:
                    raise ValueError
                row[name] = value
            result = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template_string(
        PAGE, features=FEATURES, choices=CHOICES, numbers=NUMBERS,
        values=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
