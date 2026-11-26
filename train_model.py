"""Train the student learning-outcome classifier from the project CSV.

Expected target column: learning_outcome
Expected feature columns are listed in FEATURES below.
Run: python train_model.py --data data/AI_Personalized_Learning.csv
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEATURES = [
    "age", "gender", "education_level", "learning_style", "previous_gpa",
    "completed_modules", "avg_time_per_module", "engagement_score",
    "distraction_events", "quiz_accuracy", "feedback_score",
    "contextual_difficulty_level", "path_efficiency_score"
]
TARGET = "learning_outcome"
CATEGORICAL = ["gender", "education_level", "learning_style", "contextual_difficulty_level"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/AI_Personalized_Learning.csv")
    args = parser.parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}. Put the CSV in the data folder or pass --data.")
    df = pd.read_csv(data_path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit("Dataset is missing required columns: " + ", ".join(missing))
    df = df[FEATURES + [TARGET]].dropna(subset=[TARGET])
    X, y = df[FEATURES], df[TARGET].astype(str)
    if y.nunique() < 2:
        raise SystemExit("The target column must contain at least two classes.")
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])
    classifier = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print("Classification report:\n", classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    out = Path("models")
    out.mkdir(exist_ok=True)
    joblib.dump(pipeline, out / "student_model.pkl")
    print(f"Saved trained pipeline to {out / 'student_model.pkl'}")

if __name__ == "__main__":
    main()
