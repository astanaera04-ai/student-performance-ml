# 🎓 Student at-risk early-warning model

![ci](https://github.com/astanaera04-ai/student-performance-ml/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E)

**Can a school tell which students will fail maths before it happens, and how early?**

This project builds an end-to-end machine-learning system that flags students at risk of failing their
final maths exam (grade below 10 out of 20). It answers the question for three moments in the
school year, compares five models with proper cross-validation, checks the model for bias, and
serves it through a **REST API** and an **interactive Streamlit app**.

It continues my [exploratory analysis of the same data](https://github.com/astanaera04-ai/Python/blob/main/ML_and_AI_course/Week_4/Bek_Orazbek_34_EDA.ipynb).

## Key results

| When the prediction is made | Best model | Test ROC-AUC (95% CI) | At-risk students caught | Precision |
|---|---|---|---|---|
| **Start of year**: background and habits only | Logistic regression | **0.72** (0.56–0.85) | 79% (15 of 19) | 31% |
| **After 1st period**: + grade G1 | Random forest | **0.95** (0.90–0.99) | 89% (17 of 19) | 68% |
| **After 2nd period**: + grades G1, G2 | Logistic regression | **0.96** (0.92–0.99) | 68% (13 of 19) | 87% |

Held-out test set: 72 students, 19 of them at risk. Confidence intervals come from 2,000 bootstrap resamples.

**What I learned from it**

1. **Timing matters more than the algorithm.** In every scenario the four real models are close to each other,
   but adding the first-period grade lifts cross-validated ROC-AUC from 0.69 to 0.91. A school gets far more
   from an early test than from a fancier model.
2. **Without grades, the model is a screening tool, not a verdict.** To catch 79% of at-risk students at the
   start of the year it flags about two thirds of the class. If a school can only support the 20%
   highest-risk students, the model reaches 47% of the at-risk ones, compared with 20% for a random pick.
3. **I found and fixed a data artifact that the model had learned.** My first model said that a student with
   **0 absences** is *riskier* than one with a few absences. The cause: 38 students have a final grade of
   exactly 0, and **all 38** have 0 recorded absences. They did not sit the final exam (13 of them had
   already left by the second period), and their absences were simply not recorded. Among the other students,
   those with 0 absences fail at a normal rate (28%). I removed the 38 from modelling, because dropping out is a
   different problem that needs data this dataset does not have. After the fix, 0 absences scores lower than
   4 absences, as expected. A test now guards this.

<p>
  <img src="reports/figures/model_comparison.png" width="640" alt="ROC-AUC of five models in three scenarios">
</p>
<p>
  <img src="reports/figures/roc_test.png" width="380" alt="ROC curves on the test set">
  <img src="reports/figures/feature_importance_early.png" width="450" alt="Permutation feature importance">
</p>

## Fairness check

Girls fail maths slightly more often in this data (28% compared with 23%). I compared the start-of-year model
with and without the `sex` column:

| Start-of-year model | CV ROC-AUC | Flagged: girls | Flagged: boys |
|---|---|---|---|
| with `sex` | 0.696 ± 0.072 | 70% | 59% |
| **without `sex` (shipped)** | **0.694 ± 0.073** | **70%** | **63%** |

Dropping `sex` costs nothing in accuracy and narrows the gap a little, so **none of the shipped models use it**.
A test checks that changing `sex` never changes a prediction. Recall is about the same for both groups on
the test set (79% and 80%). Before the data fix above, the gap was much larger (86% compared with 53%),
so cleaning the data did more for fairness than removing the column.

## How it works

```
data/raw/student-mat.csv ──► validate ──► FeatureEngineer ──► ColumnTransformer ──► model
                                          (domain features)   (one-hot, scaling,
                                                                drops grades the
                                                                scenario can't see)
```

- **Leakage-safe by design.** Every step is inside one scikit-learn `Pipeline`, so cross-validation, training and
  the API apply exactly the same transformations. Each scenario's preprocessor physically drops the grades
  that would not exist yet at that point in the year, and a test asserts it.
- **Evaluation protocol.** Stratified 80/20 split → randomized hyper-parameter search (5-fold CV) for each
  model → comparison with 5×3 repeated CV → decision threshold chosen on out-of-fold predictions to
  reach ≥ 80% recall → a single final evaluation on the untouched test set.
- **Why recall first.** Missing a student who will fail costs more than an extra check-in with a teacher.
  After the 2nd period the threshold chosen in cross-validation reached only 68% recall on the
  test set. With 19 at-risk test students, that is 3 students short of the target, so the next step is
  to re-check the threshold on more data.
- **Engineered features:** highest parent education, weighted weekly alcohol use, social score,
  "any past failure", and absence bands.
- **Models compared:** majority baseline, logistic regression, RBF SVM (with probability calibration),
  random forest and histogram gradient boosting, all with class weighting for the 26% / 74% imbalance.

## Project structure

```
src/student_ml/
├── config.py      # paths, column groups, the three scenarios
├── data.py        # loading, schema validation, target
├── features.py    # FeatureEngineer + preprocessing
├── models.py      # candidate models and search spaces
├── train.py       # tuning, CV comparison, threshold, final evaluation, saving
├── evaluate.py    # metrics, bootstrap CI, permutation importance, subgroup report
├── report.py      # figures, fairness experiment, top-k analysis
├── predict.py     # load a model and score students
└── __main__.py    # CLI
api/main.py        # FastAPI service with validated request schema
app/               # Streamlit demo
models/            # trained models (~80 KB), one per scenario
reports/           # metrics.json, analysis.json, figures
tests/             # 32 tests: data, pipeline and leakage, API, fairness
```

## Run it

```bash
git clone https://github.com/astanaera04-ai/student-performance-ml.git
cd student-performance-ml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,app,dev]"

make train     # retrain everything (~5 min), writes models/ and reports/metrics.json
make report    # figures and analysis
make test      # 32 tests
make app       # Streamlit demo at http://localhost:8501
make api       # API at http://localhost:8000/docs
```

Score a CSV file from the command line:

```bash
python -m student_ml predict my_students.csv --scenario after_g1 -o scored.csv
```

### API

```bash
curl -X POST "http://localhost:8000/predict?scenario=after_g1" \
  -H "Content-Type: application/json" \
  -d '{"sex":"F","age":17,"Medu":2,"Fedu":2,"studytime":2,"failures":1,"absences":10,"goout":4,"G1":9}'
```

```json
{"risk_probability": 0.7996, "at_risk": true, "risk_level": "high", "scenario": "after_g1", "model": "Random forest"}
```

| Endpoint | |
|---|---|
| `GET /health` | service status |
| `GET /models` | scenarios, chosen model, threshold and test metrics |
| `POST /predict?scenario=…` | one student |
| `POST /predict/batch?scenario=…` | up to 1,000 students |

Inputs are validated by Pydantic: wrong categories, out-of-range numbers or a missing grade for the chosen
scenario return a clear `422` error.

### Docker

```bash
docker build -t student-ml-api .
docker run -p 8000:8000 student-ml-api
```

## Limitations

- **Small and old data:** 395 students (357 after removing those who missed the exam) from two Portuguese schools in 2005–2006. The confidence intervals are
  wide, and the model will not transfer to other schools or countries without retraining and validation.
- The start-of-year model only ranks students roughly. It should start a conversation with a teacher and
  must not be used to label students.
- Grades and habits are self-reported survey answers.
- Class weighting pushes predicted probabilities up (a typical student scores above the 26% base rate).
  Treat `risk_probability` as a ranking score. The decision threshold already accounts for this;
  calibrating the probabilities is a planned next step.

## Data

P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008.
[UCI Machine Learning Repository: Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance),
licensed CC BY 4.0. The maths course file (`student-mat.csv`) is included in `data/raw/`.

---
Author: **Urazbek Bek**, Software Engineering student · [Portfolio](https://github.com/astanaera04-ai/my-first-app) · [GitHub](https://github.com/astanaera04-ai)
