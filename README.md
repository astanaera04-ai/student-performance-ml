# 🎓 Student at-risk prediction

![ci](https://github.com/astanaera04-ai/student-performance-ml/actions/workflows/ci.yml/badge.svg)

A machine-learning model that predicts which students will **fail their final maths exam**
(grade below 10 out of 20), so a school can help them early. It continues my
[exploratory analysis of the same data](https://github.com/astanaera04-ai/Python/tree/master/ML_and_AI_course/Week4_EDA).

**Question:** how early can we spot a struggling student?

## Results

I compared three models with 5-fold cross-validation, then tested the best one once on 72 students it had
never seen (19 of them at risk).

| When we predict | Best model | Cross-validation ROC-AUC | Test ROC-AUC | At-risk students caught |
|---|---|---|---|---|
| **Start of year** (no grades yet) | Logistic regression | 0.68 | **0.72** | 10 of 19 |
| **After the 1st period** (grade G1 known) | Logistic regression | 0.91 | **0.94** | 17 of 19 |

<img src="reports/roc_test.png" width="420" alt="ROC curves on the test set">

**What I learned**

1. **One early grade matters more than the choice of model.** Adding the first-period grade raises ROC-AUC
   from 0.68 to 0.91. At the start of the year the model is only a rough screening tool.
2. **A simple model won.** On 357 students, logistic regression beat random forest and gradient boosting.
   With little data, the more complex models overfit.
3. **I found a problem in the data.** 38 students have a final grade of 0, and *all* of them have 0 absences.
   They did not sit the exam, and their absences were never recorded. My first model learned the false rule
   "0 absences = risk". I removed these students, and a test checks this.

## How it works

1. `src/data.py` loads the CSV, removes the 38 students who missed the exam and adds the target
   `at_risk` (final grade below 10).
2. `src/model.py` builds a scikit-learn **Pipeline**: one-hot encoding for text columns, scaling for numbers,
   then the model. Because everything is in one pipeline, cross-validation does not leak information.
   The start-of-year model cannot see any grades. Neither model uses the student's sex.
3. `src/train.py` compares logistic regression, random forest and gradient boosting, keeps the best,
   tests it, and saves the models and the ROC chart.
4. `app/streamlit_app.py` is a small demo: change a student's habits and see the predicted risk.

```
data/student-mat.csv     # UCI Student Performance dataset (maths course)
src/                     # data.py, model.py, train.py
app/streamlit_app.py     # demo app
models/                  # trained models
reports/                 # metrics.json and the ROC chart
tests/                   # 8 tests
```

## Run it

```bash
git clone https://github.com/astanaera04-ai/student-performance-ml.git
cd student-performance-ml
pip install -r requirements.txt

python src/train.py                  # train and compare the models (~20 s)
pytest                               # run the tests
streamlit run app/streamlit_app.py   # open the demo
```

## Limitations

- Small, old data: 357 students from two Portuguese schools in 2005–2006.
- At the start of the year the model misses about half of the at-risk students. It should start a
  conversation with a teacher, never label a student.

## Data

P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008.
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance), CC BY 4.0.

---
Author: **Urazbek Bek**, Software Engineering student · [GitHub](https://github.com/astanaera04-ai)
