# AI-Based Student Performance Prediction System

## 1. Abstract
This project uses machine learning to predict a student's academic
performance — both their expected final grade and their likelihood
of passing — based on measurable factors such as study habits,
attendance, prior academic history, and socio-personal conditions.
The goal is to give teachers and academic counselors an early-warning
tool so at-risk students can be identified and supported before they
fall behind, rather than after a course has already ended.

## 2. Problem Statement
Educational institutions often only discover that a student is
struggling after final exams, when it is too late to intervene.
Manually tracking every student's risk factors (attendance dips,
falling grades, personal circumstances) does not scale as class
sizes grow. An automated, data-driven prediction system can flag
at-risk students early and continuously, enabling timely academic
support.

## 3. Objectives
- Collect/simulate structured data about student habits and background.
- Engineer features that are known to correlate with academic outcomes.
- Train and compare machine learning models to:
  1. Predict a student's numeric final grade (regression).
  2. Classify a student as likely to Pass or Fail (classification).
- Evaluate model performance with standard metrics.
- Provide an easy-to-use interface (web app) for non-technical staff
  (teachers/counselors) to get predictions for a given student.

## 4. System Architecture
```
                ┌─────────────────────┐
                │   Data Source(s)     │
                │ (LMS, gradebook,     │
                │  attendance system)  │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Data Preprocessing  │
                │ (cleaning, encoding, │
                │  feature engineering)│
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   Model Training     │
                │ (Regression +        │
                │  Classification)     │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Trained Models      │
                │  (saved as .pkl)     │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Prediction App      │
                │  (Streamlit UI)      │
                │  used by teachers/   │
                │  counselors          │
                └─────────────────────┘
```

## 5. Dataset & Features
This project ships with a **synthetic data generator**
(`data/generate_data.py`) so it can be run end-to-end without
needing a real institutional dataset. In production, this would be
replaced with a live extract from your LMS/ERP.

| Feature | Description | Type |
|---|---|---|
| StudyHoursPerWeek | Self-reported weekly study time | Numeric |
| AttendancePercentage | % of classes attended | Numeric |
| PreviousGrade | Prior term's grade (0–100) | Numeric |
| SleepHoursPerNight | Average sleep | Numeric |
| ParentalEducation | Highest parental education level | Categorical (0–3) |
| ExtracurricularActivities | Participates in extracurriculars | Binary |
| InternetAccess | Has internet access at home | Binary |
| PartTimeJob | Holds a part-time job | Binary |
| FamilySupport | Level of family academic support | Categorical (0–2) |
| Absences | Number of absences this term | Numeric |
| **FinalGrade** (target) | Final grade, 0–100 | Numeric |
| **Passed** (target) | Pass (≥40) / Fail | Binary |

## 6. Methodology
1. **Data collection/generation** — structured student records.
2. **Preprocessing** — no missing values in the synthetic set; in
   real data this stage would handle missing values, outlier
   capping, and categorical encoding.
3. **Feature engineering** — features chosen based on educational
   research linking attendance, study time, and prior performance to
   outcomes.
4. **Model training**:
   - *Regression*: Linear Regression and Random Forest Regressor,
     to predict the numeric final grade.
   - *Classification*: Random Forest Classifier, to predict
     Pass/Fail.
5. **Evaluation**:
   - Regression: MAE, RMSE, R².
   - Classification: Accuracy, Precision, Recall, F1-score, confusion
     matrix.
6. **Deployment** — a Streamlit web app lets a user enter a student's
   profile and receive an instant prediction plus a risk flag.

## 7. Tech Stack
- **Language**: Python 3
- **Data handling**: pandas, numpy
- **Modeling**: scikit-learn
- **Visualization**: matplotlib
- **App/UI**: Streamlit
- **Model persistence**: joblib

## 8. How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the (synthetic) dataset
python data/generate_data.py

# 3. Train and evaluate both models
python train_model.py

# 4. Launch the interactive prediction app
streamlit run app.py
```

## 9. Evaluation Results (example run on synthetic data)
Random Forest outperforms plain Linear Regression on the grade
prediction task since it captures non-linear interactions (e.g.,
diminishing returns of study hours, combined effects of attendance
and family support). The classifier typically achieves ~85–90%
accuracy on the synthetic dataset — real-world accuracy will depend
heavily on data quality and how predictive the available features
actually are.

Feature importance plots (`models/*_feature_importance.png`,
generated after training) typically show **PreviousGrade**,
**AttendancePercentage**, and **StudyHoursPerWeek** as the strongest
predictors — consistent with educational research.

## 10. Ethical Considerations
- **Not a sole decision-maker**: predictions should support, not
  replace, teacher and counselor judgement.
- **Bias risk**: models trained on historical data can encode
  existing biases (e.g., against students from lower socio-economic
  backgrounds). Regular fairness audits across demographic groups
  are recommended before real deployment.
- **Privacy**: student data is sensitive; access should be
  restricted, and data should be anonymized/aggregated wherever
  possible.
- **Avoid labeling effects**: a "flagged" student should be offered
  support, not stigmatized or given reduced expectations.

## 11. Future Enhancements
- Incorporate real-time LMS data (assignment submission timeliness,
  quiz scores, forum engagement) for early-term predictions.
- Add explainability (e.g., SHAP values) so teachers see *why* a
  student was flagged.
- Build a time-series/early-warning version that updates predictions
  weekly through the term instead of once at the end.
- Add a dashboard for counselors to track a whole class/cohort at
  once instead of one student at a time.
- Explore deep learning (e.g., LSTM on weekly engagement sequences)
  once enough longitudinal data is available.

## 12. Project Structure
```
student_performance_prediction/
├── data/
│   ├── generate_data.py       # synthetic dataset generator
│   └── student_data.csv       # generated on first run
├── models/                    # trained models + plots (generated)
├── train_model.py             # training & evaluation pipeline
├── app.py                     # Streamlit prediction app
├── requirements.txt
└── README.md
```

## 13. Conclusion
This project demonstrates a full, working pipeline for AI-based
student performance prediction — from data generation through model
training, evaluation, and an interactive prediction interface. It
can serve as an academic project submission as-is, or as a
foundation to plug in a real institutional dataset for production
use.
