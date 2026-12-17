"""
generate_data.py
-----------------
Generates a synthetic student performance dataset for the
AI-Based Student Performance Prediction System.

In a real deployment, this file would be replaced by an ETL script
that pulls data from a college's LMS / ERP (attendance system,
gradebook, library logs, etc.). Here we simulate realistic data so
the rest of the pipeline (training, evaluation, app) can be run
end-to-end without needing an external dataset.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_STUDENTS = 1500


def generate_dataset(n=N_STUDENTS):
    student_id = np.arange(1, n + 1)

    study_hours = np.clip(np.random.normal(12, 5, n), 0, 40)          # hrs/week
    attendance = np.clip(np.random.normal(80, 12, n), 30, 100)        # %
    previous_grade = np.clip(np.random.normal(65, 15, n), 0, 100)     # last term score
    sleep_hours = np.clip(np.random.normal(6.5, 1.5, n), 3, 10)       # hrs/night
    parental_education = np.random.choice(
        [0, 1, 2, 3], size=n, p=[0.15, 0.35, 0.35, 0.15]
    )  # 0=None,1=HighSchool,2=Bachelors,3=Masters+
    extracurricular = np.random.choice([0, 1], size=n, p=[0.55, 0.45])
    internet_access = np.random.choice([0, 1], size=n, p=[0.2, 0.8])
    part_time_job = np.random.choice([0, 1], size=n, p=[0.7, 0.3])
    family_support = np.random.choice([0, 1, 2], size=n, p=[0.2, 0.5, 0.3])
    absences = np.clip(np.random.poisson(5, n) - (attendance - 80) / 10, 0, 30)

    # ---- Simulate a realistic underlying relationship + noise ----
    final_grade = (
        0.28 * previous_grade
        + 0.9 * study_hours
        + 0.25 * attendance
        + 3.0 * family_support
        + 2.0 * parental_education
        + 1.5 * internet_access
        - 1.2 * part_time_job
        - 0.8 * absences
        + 1.2 * (sleep_hours - 6.5)
        + np.random.normal(0, 6, n)  # random noise
    )

    # Rescale roughly into 0-100
    final_grade = np.clip(
        (final_grade - final_grade.min())
        / (final_grade.max() - final_grade.min())
        * 100,
        0,
        100,
    )

    passed = (final_grade >= 40).astype(int)

    df = pd.DataFrame(
        {
            "StudentID": student_id,
            "StudyHoursPerWeek": np.round(study_hours, 1),
            "AttendancePercentage": np.round(attendance, 1),
            "PreviousGrade": np.round(previous_grade, 1),
            "SleepHoursPerNight": np.round(sleep_hours, 1),
            "ParentalEducation": parental_education,
            "ExtracurricularActivities": extracurricular,
            "InternetAccess": internet_access,
            "PartTimeJob": part_time_job,
            "FamilySupport": family_support,
            "Absences": np.round(absences).astype(int),
            "FinalGrade": np.round(final_grade, 1),
            "Passed": passed,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/student_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} student records -> {out_path}")
    print(df.head())
