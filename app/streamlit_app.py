"""Interactive demo: describe a student and see the predicted risk.

Run:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from student_ml.config import SCENARIOS  # noqa: E402
from student_ml.predict import load_bundle, predict_frame  # noqa: E402

st.set_page_config(page_title="Student at-risk predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student at-risk predictor")
st.write(
    "Estimates the chance that a secondary-school student fails the final maths exam "
    "(grade below 10 out of 20). Trained on 395 Portuguese students (UCI Student Performance)."
)

labels = {
    "early": "Start of year (no grades yet)",
    "after_g1": "After the 1st period (G1 known)",
    "after_g2": "After the 2nd period (G1 and G2 known)",
}
scenario = st.radio("When are you predicting?", list(SCENARIOS), format_func=labels.get, horizontal=False)
bundle = load_bundle(scenario)

with st.form("student"):
    st.subheader("Student")
    c1, c2 = st.columns(2)
    sex = c1.selectbox("Sex", ["F", "M"], help="Not used by the model; kept for fairness checks.")
    age = c2.slider("Age", 15, 22, 17)
    failures = c1.slider("Past class failures", 0, 4, 0)
    absences = c2.number_input("Absences this year", 0, 93, 4)
    studytime = c1.select_slider("Weekly study time", options=[1, 2, 3, 4], value=2,
                                 format_func={1: "< 2 h", 2: "2–5 h", 3: "5–10 h", 4: "> 10 h"}.get)
    goout = c2.slider("Goes out with friends (1 low – 5 high)", 1, 5, 3)
    higher = c1.selectbox("Wants higher education", ["yes", "no"])
    schoolsup = c2.selectbox("Gets extra school support", ["no", "yes"])

    st.subheader("Family")
    c3, c4 = st.columns(2)
    edu = {0: "none", 1: "primary (4th grade)", 2: "5th–9th grade", 3: "secondary", 4: "higher"}
    medu = c3.selectbox("Mother's education", list(edu), index=3, format_func=edu.get)
    fedu = c4.selectbox("Father's education", list(edu), index=2, format_func=edu.get)
    jobs = ["teacher", "health", "services", "at_home", "other"]
    mjob = c3.selectbox("Mother's job", jobs, index=4)
    famsup = c4.selectbox("Family helps with studies", ["yes", "no"])
    famrel = c3.slider("Family relationships (1 bad – 5 excellent)", 1, 5, 4)
    walc = c4.slider("Weekend alcohol (1 very low – 5 very high)", 1, 5, 1)

    g1 = g2 = 0
    if "G1" in SCENARIOS[scenario].grade_cols:
        st.subheader("Grades so far (0–20)")
        c5, c6 = st.columns(2)
        g1 = c5.slider("G1: first period", 0, 20, 10)
        if "G2" in SCENARIOS[scenario].grade_cols:
            g2 = c6.slider("G2: second period", 0, 20, 10)

    submitted = st.form_submit_button("Predict risk", type="primary")

if submitted:
    student = pd.DataFrame([{
        "school": "GP", "sex": sex, "age": age, "address": "U", "famsize": "GT3", "Pstatus": "T",
        "Medu": medu, "Fedu": fedu, "Mjob": mjob, "Fjob": "other", "reason": "course", "guardian": "mother",
        "traveltime": 1, "studytime": studytime, "failures": failures, "schoolsup": schoolsup,
        "famsup": famsup, "paid": "no", "activities": "no", "nursery": "yes", "higher": higher,
        "internet": "yes", "romantic": "no", "famrel": famrel, "freetime": 3, "goout": goout,
        "Dalc": 1, "Walc": walc, "health": 3, "absences": absences, "G1": g1, "G2": g2,
    }])
    result = predict_frame(student, scenario).iloc[0]
    probability = float(result.risk_probability)

    st.metric("Risk of failing", f"{probability:.0%}")
    st.progress(probability)
    if result.risk_level == "high":
        st.error("High risk: this student should get support now.")
    elif result.risk_level == "elevated":
        st.warning("Elevated risk: flagged for a check-in with the teacher.")
    else:
        st.success("Low risk: no action needed right now.")

    metrics = bundle["test_metrics"]
    st.caption(
        f"Model: {bundle['model_name']}. It flags students above {bundle['threshold']:.0%}; "
        f"on the held-out test set it caught {metrics['recall']:.0%} of at-risk students "
        f"(ROC-AUC {metrics['roc_auc']:.2f})."
    )

with st.expander("How reliable is this?"):
    st.write(
        "- At the **start of the year** the model only knows background and habits, so it is a rough "
        "screening tool (ROC-AUC ≈ 0.7): it catches most at-risk students but also flags many who will pass.\n"
        "- Once **grades** are known it becomes much more accurate (ROC-AUC ≈ 0.95).\n"
        "- The data is small (395 students from two schools in Portugal, 2005–2006). "
        "Do not use it for real decisions about students without validating on your own data."
    )
