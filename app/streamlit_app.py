"""Interactive demo. Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_data  # noqa: E402
from model import feature_columns  # noqa: E402

st.set_page_config(page_title="Student at-risk predictor", page_icon="🎓")
st.title("🎓 Student at-risk predictor")
st.write("Estimates the chance that a student fails the final maths exam (grade below 10 out of 20).")

scenario = st.radio(
    "When are you predicting?",
    ["early", "after_g1"],
    format_func={"early": "Start of year (no grades yet)", "after_g1": "After the 1st period (G1 known)"}.get,
)
bundle = joblib.load(ROOT / "models" / f"{scenario}.joblib")

# Start from a typical student (most common value of every column), then let the user change the key ones.
df = load_data()
student = {c: df[c].mode()[0] for c in feature_columns()}

c1, c2 = st.columns(2)
student["failures"] = c1.slider("Past class failures", 0, 3, 0)
student["absences"] = c2.slider("Absences", 0, 30, 4)
student["studytime"] = c1.select_slider(
    "Weekly study time", [1, 2, 3, 4], 2, format_func={1: "< 2 h", 2: "2–5 h", 3: "5–10 h", 4: "> 10 h"}.get
)
student["goout"] = c2.slider("Goes out with friends (1 low – 5 high)", 1, 5, 3)
student["higher"] = c1.selectbox("Wants higher education", ["yes", "no"])
student["schoolsup"] = c2.selectbox("Gets extra school support", ["no", "yes"])
if scenario == "after_g1":
    student["G1"] = st.slider("First-period grade G1 (0–20)", 0, 20, 10)

risk = bundle["pipeline"].predict_proba(pd.DataFrame([student]))[0, 1]
st.metric("Risk of failing", f"{risk:.0%}")
st.progress(float(risk))
if risk >= 0.5:
    st.warning("At risk: this student should get support.")
else:
    st.success("Not at risk right now.")

test = bundle["test"]
st.caption(
    f"Model: {bundle['model_name']}. On unseen test students: ROC-AUC {test['roc_auc']:.2f}, "
    f"caught {test['recall']:.0%} of at-risk students. Trained on 357 Portuguese students; "
    "use it to start a conversation, not to label a student."
)
