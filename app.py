"""Loan approval predictor: single-file Flask app."""
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

MODEL_PATH = Path(__file__).resolve().parent / "naive.pkl"

# Dropdown label -> number used in training (alphabetical label encoding)
CHOICES = {
    "person_home_ownership": {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3},
    "loan_intent": {"Debt consolidation": 0, "Education": 1, "Home improvement": 2,
                    "Medical": 3, "Personal": 4, "Venture": 5},
    "previous_loan_defaults_on_file": {"No": 0, "Yes": 1},
}

# name: (label, minimum, maximum, step, default)
NUMBERS = {
    "person_age": ("Age", 18, 100, 1, 28),
    "person_income": ("Annual income ($)", 1000, 10000000, 1, 60000),
    "person_emp_exp": ("Work experience (years)", 0, 80, 1, 4),
    "loan_amnt": ("Loan amount ($)", 500, 100000, 1, 8000),
    "loan_int_rate": ("Interest rate (%)", 5, 25, 0.01, 11),
    "cb_person_cred_hist_length": ("Credit history (years)", 0, 50, 1, 5),
    "credit_score": ("Credit score", 300, 850, 1, 650),
}

LABELS = {
    "person_home_ownership": "Home ownership",
    "loan_intent": "Loan purpose",
    "previous_loan_defaults_on_file": "Previous loan default",
    **{name: spec[0] for name, spec in NUMBERS.items()},
}

SECTIONS = [
    ("Applicant", ["person_age", "person_income", "person_emp_exp", "person_home_ownership"]),
    ("Loan request", ["loan_amnt", "loan_intent", "loan_int_rate"]),
    ("Credit profile", ["credit_score", "cb_person_cred_hist_length",
                        "previous_loan_defaults_on_file"]),
]

# Only load pickle files you trust: loading one can run code.
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Predictor</title>
<style>
:root { --ink:#24143f; --muted:#7a6b93; --accent:#7c3aed; --line:#e7ddf7; --paper:#f8f5ff; --card:#fff; --side:#2e1065; --button:#db2777; --on-button:#fff; }
[data-theme=dark] { --ink:#eef0fb; --muted:#9aa1c7; --accent:#6366f1; --line:#2a3054; --paper:#0d1020; --card:#171b33; --side:#080a16; --button:#22d3ee; --on-button:#06202a; }
[data-theme=red] { --ink:#2b1414; --muted:#8a6a6a; --accent:#be123c; --line:#f3dada; --paper:#fff6f5; --card:#fff; --side:#4c0519; --button:#ea580c; --on-button:#fff; }
[data-theme=blue] { --ink:#0c2440; --muted:#5b7290; --accent:#0284c7; --line:#d6e6f5; --paper:#f2f8fe; --card:#fff; --side:#0c4a6e; --button:#0ea5e9; --on-button:#fff; }
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:Inter,"Segoe UI",system-ui,sans-serif; background:var(--paper); color:var(--ink); line-height:1.5; }
.shell { display:grid; grid-template-columns:320px minmax(0,1fr); min-height:100vh; }

/* Sidebar */
aside { background:var(--side); color:#e9edfa; padding:32px 28px; position:sticky; top:0; height:100vh; overflow-y:auto; }
.brand { font-size:1.25rem; font-weight:700; margin-bottom:32px; }
.brand span { color:var(--button); margin-left:6px; }
.score { --tone:#8c98bd; background:rgba(255,255,255,.07); border-radius:18px; padding:22px; }
.score.stay { --tone:#60c5fa; }
.score.leave { --tone:#fb7185; }
.caption, dt { font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; color:#a7b2d6; }
.big { font-size:4.2rem; font-weight:700; line-height:1.15; color:var(--tone); }
.big small { font-size:1.6rem; }
.meter { height:8px; background:rgba(255,255,255,.14); border-radius:8px; overflow:hidden; margin:8px 0 14px; }
.meter div { height:100%; background:var(--tone); }
.verdict { font-weight:600; font-size:1.1rem; }
.error { background:#fef3c7; color:#92400e; border-radius:10px; padding:12px; margin-top:16px; font-size:.9rem; }
dl { margin:28px 0 18px; }
dl div { display:flex; justify-content:space-between; align-items:center; padding:11px 0; border-bottom:1px solid rgba(255,255,255,.1); }
dd { font-weight:600; }
.note { font-size:.8rem; color:#a7b2d6; }

/* Form */
main { padding:40px 44px; max-width:920px; width:100%; }
h1 { font-size:1.9rem; letter-spacing:-.02em; }
.sub { color:var(--muted); margin-bottom:12px; }
h2 { display:flex; align-items:center; gap:10px; font-size:1.05rem; margin:28px 0 14px; }
h2 span { color:var(--on-button); width:28px; height:28px; border-radius:50%; background:var(--button); display:grid; place-items:center; font-size:.85rem; }
.cards { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
fieldset { border:1px solid var(--line); background:var(--card); border-radius:14px; padding:16px 18px; min-width:0; }
legend { float:left; width:100%; font-size:.85rem; font-weight:600; margin-bottom:12px; }
.options, .slider { clear:both; }
.options { display:flex; flex-wrap:wrap; gap:8px; }
.options label { position:relative; flex:1; cursor:pointer; }
.options input { position:absolute; opacity:0; }
.options span { display:block; text-align:center; white-space:nowrap; padding:9px 12px; border:1px solid var(--line); border-radius:9px; font-size:.9rem; }
.options input:checked + span { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
.options input:focus-visible + span { outline:3px solid var(--button); }
.slider output { display:block; font-size:1.5rem; font-weight:700; color:var(--accent); }
.slider input { width:100%; accent-color:var(--accent); }
.ends { display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted); }
.actions { display:flex; align-items:center; gap:20px; margin-top:28px; }
button { font:inherit; font-weight:700; background:var(--button); color:var(--on-button); border:0; border-radius:10px; padding:14px 34px; cursor:pointer; }
button:hover { background:var(--button); }
.actions a { color:var(--muted); }

@media (max-width:900px) {
  .shell { grid-template-columns:1fr; }
  aside { position:static; height:auto; }
  main { padding:28px 20px; }
}
@media (max-width:560px) { .cards { grid-template-columns:1fr; } }

/* Full screen */
main { max-width:none; display:flex; flex-direction:column; padding:clamp(16px,3.5vh,40px) clamp(20px,3vw,56px); }
form { flex:1; display:flex; flex-direction:column; }
.cards { flex:1; grid-auto-rows:1fr; }
fieldset { display:flex; flex-direction:column; justify-content:center; }
legend, .options, .slider { flex:none; }
h2 { margin:clamp(10px,2.2vh,28px) 0 clamp(8px,1.4vh,14px); }
.actions { margin-top:clamp(12px,2.4vh,28px); }
@media (min-width:901px) and (max-height:900px) {
  h1 { font-size:1.5rem; }
  .sub { margin-bottom:0; }
  h2 span { color:var(--on-button); width:22px; height:22px; }
  .cards { gap:10px; }
  fieldset { padding:8px 14px; }
  legend { margin-bottom:4px; }
  .options span { padding:5px 10px; }
  .slider output { font-size:1.1rem; line-height:1.2; }
  .slider input { display:block; }
  .ends { font-size:.7rem; line-height:1.2; }
  button { padding:9px 28px; }
  aside { padding:20px 24px; }
  .brand { margin-bottom:16px; }
  .big { font-size:3.2rem; }
  dl { margin:14px 0 10px; }
  dl div { padding:7px 0; }
}
  .options-select, .field { width:100%; height:44px; padding:0 12px; font:inherit; border:1px solid var(--line); border-radius:9px; background:var(--card); color:var(--ink); clear:both; }
.field:focus { outline:3px solid var(--button); }
@media (min-width:901px) { aside { position:static; height:auto; } .cards { grid-template-columns:repeat(4,minmax(0,1fr)); } .options { flex-wrap:wrap; } .options span { padding-left:6px; padding-right:6px; } }
.field { color:var(--ink); background:var(--card); }
.themes { display:flex; gap:10px; margin:-4px 0 20px; }
.themes button { width:28px; height:28px; padding:0; border-radius:50%; border:2px solid #fff; cursor:pointer; }
.themes button[aria-pressed=true] { outline:3px solid #fff; outline-offset:2px; }
</style>
</head>
<body>
<div class="shell">
  <aside id="result" aria-live="polite">
    <div class="brand">Loan<span>Check</span></div>
    <div class="themes" aria-label="Choose a theme">
      {% for key, label, color in [("purple","Purple","#7c3aed"),("dark","Dark","#0d1020"),("red","Red","#be123c"),("blue","Blue","#0ea5e9")] %}
      <button type="button" data-pick="{{ key }}" title="{{ label }}" aria-label="{{ label }} theme" style="background:{{ color }}"></button>
      {% endfor %}
    </div>
    <div class="score {{ ('stay' if result.approved else 'leave') if result else 'idle' }}">
      <p class="caption">Approval score</p>
      <p class="big">{% if result %}{{ result.score }}<small>%</small>{% else %}&ndash;{% endif %}</p>
      <div class="meter"><div style="width: {{ result.score if result else 0 }}%"></div></div>
      <p class="verdict">{% if result %}{{ "Likely to be approved" if result.approved else "Likely to be rejected" }}{% else %}Awaiting details{% endif %}</p>
    </div>
    {% if error %}<p class="error">{{ error }}</p>{% endif %}
    {% if result %}<dl><div><dt>Loan to income</dt><dd>{{ result.ratio }}%</dd></div></dl>{% endif %}
    <p class="note">Educational demo trained on synthetic data. Not a real lending decision.</p>
  </aside>
  <main>
    <h1>Loan approval check</h1>
    <p class="sub">Complete the application, then check the result.</p>
    <form method="post" action="/#result">
      {% for title, names in sections %}
      <h2><span>{{ loop.index }}</span>{{ title }}</h2>
      <div class="cards">
        {% for name in names %}
        <fieldset>
          <legend>{{ labels[name] }}</legend>
          {% if name == "previous_loan_defaults_on_file" or name == "person_home_ownership" %}
          <div class="options">
            {% for text in choices[name] %}
            <label>
              <input type="radio" name="{{ name }}" value="{{ text }}" required
                     {% if form.get(name) == text or (not form.get(name) and loop.first) %}checked{% endif %}>
              <span>{{ text }}</span>
            </label>
            {% endfor %}
          </div>
          {% elif name in choices %}
          <select class="field" name="{{ name }}" aria-label="{{ labels[name] }}">
            {% for text in choices[name] %}
            <option {% if form.get(name) == text %}selected{% endif %}>{{ text }}</option>
            {% endfor %}
          </select>
          {% else %}
          {% set label, low, high, step, default = numbers[name] %}
          <input class="field" type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}"
                 value="{{ form.get(name, default) }}" aria-label="{{ labels[name] }}" required>
          {% endif %}
        </fieldset>
        {% endfor %}
      </div>
      {% endfor %}
      <div class="actions"><button type="submit">Check application</button><a href="/">Reset</a></div>
    </form>
  </main>
</div>
<script>
  const picks = document.querySelectorAll("[data-pick]");
  function setTheme(name) {
    document.documentElement.dataset.theme = name;
    picks.forEach(b => b.setAttribute("aria-pressed", b.dataset.pick === name));
    try { localStorage.setItem("theme", name); } catch (e) {}
  }
  let saved = "purple";
  try { saved = localStorage.getItem("theme") || saved; } catch (e) {}
  setTheme(saved);
  picks.forEach(b => b.onclick = () => setTheme(b.dataset.pick));
</script>
</body>
</html>
"""

app = Flask(__name__)


def read_form(form):
    """Validate the form and return a one-row table in the model's column order."""
    row = {}
    for name in model.feature_names_in_:
        if name in CHOICES:
            row[name] = CHOICES[name][form[name]]
        elif name in NUMBERS:
            _, low, high, _, _ = NUMBERS[name]
            value = float(form[name])
            if not low <= value <= high:
                raise ValueError(name)
            row[name] = value
    # Calculated for the user: loan amount as a fraction of income
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)
    return pd.DataFrame([row])[list(model.feature_names_in_)]


def predict(data):
    probability = model.predict_proba(data)[0][list(model.classes_).index(1)]
    return {
        "approved": bool(model.predict(data)[0] == 1),
        "score": round(float(probability) * 100),
        "ratio": round(float(data["loan_percent_income"].iloc[0]) * 100),
    }


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            result = predict(read_form(request.form))
        except (KeyError, ValueError):
            error = "Please fill in every field with a value in the allowed range."
    return render_template_string(
        PAGE, result=result, error=error, form=request.form, sections=SECTIONS,
        labels=LABELS, choices=CHOICES, numbers=NUMBERS,
    )


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5001)))
