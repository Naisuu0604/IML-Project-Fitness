"""Train and compare KNN and Decision Tree models on collected webcam samples."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from video_common import FEATURE_COUNT


ROOT = Path(__file__).parent
SAMPLES = ROOT / "data" / "video_samples.csv"
MODEL_DIR = ROOT / "models"


def train_models(samples_path=SAMPLES, model_dir=MODEL_DIR):
    samples_path = Path(samples_path)
    model_dir = Path(model_dir)
    if not samples_path.is_file():
        raise SystemExit("No labeled pose samples found. Collect webcam samples or upload labeled videos first.")
    data = pd.read_csv(samples_path)
    if "activity" not in data or len(data.columns) != FEATURE_COUNT + 1:
        raise SystemExit("Sample CSV has an unexpected format. Recollect with collect_video_samples.py.")
    if data.isna().any().any():
        raise SystemExit("Sample CSV contains missing values. Remove the bad rows or recollect samples.")

    X = data.drop(columns="activity")
    y = data["activity"].astype(str)
    counts = y.value_counts()
    if len(counts) < 2:
        raise SystemExit("Collect samples for at least two activities.")
    if counts.min() < 4:
        raise SystemExit("Collect at least four samples per activity before training; 20 or more is recommended.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    models = {
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "tree": DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_leaf=2),
    }
    model_dir.mkdir(exist_ok=True)
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, zero_division=0)
        print(f"=== {name.upper()} ===")
        print(f"Test accuracy: {accuracy:.1%}")
        print(report)
        model_path = model_dir / f"video_{name}.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model: {model_path}\n")
        results[name] = {"accuracy": accuracy, "report": report, "path": model_path}
    return results


def main():
    try:
        train_models()
    except SystemExit as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
