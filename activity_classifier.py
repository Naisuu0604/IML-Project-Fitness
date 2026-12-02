"""Train and evaluate KNN and Decision Tree on labeled bodyweight exercise reps."""

from pathlib import Path

import joblib
import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).parent
DATA = ROOT / "data" / "fitness_repetitions.csv"
MODEL_DIR = ROOT / "models"
SPLIT_SEED = 0


def load_data(path=DATA):
    frame = pd.read_csv(path)
    required = {"participant", "activity"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Dataset must include these columns: {sorted(required)}")
    X = frame.drop(columns=["participant", "activity"])
    y = frame["activity"].astype(str)
    groups = frame["participant"]
    return X, y, groups


def participant_split(X, y, groups):
    """Select a fixed group split with all six classes represented on both sides."""
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.25, random_state=SPLIT_SEED)
    for train_idx, test_idx in splitter.split(X, y, groups):
        if set(y.iloc[train_idx]) == set(y) and set(y.iloc[test_idx]) == set(y):
            return train_idx, test_idx
    raise ValueError("Could not make a participant-held-out split containing every activity.")


def train_models(data_path=DATA, model_dir=MODEL_DIR):
    X, y, groups = load_data(data_path)
    train_idx, test_idx = participant_split(X, y, groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_people = sorted(groups.iloc[train_idx].unique().tolist())
    test_people = sorted(groups.iloc[test_idx].unique().tolist())

    models = {
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=3, random_state=42),
    }
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, predicted),
            "macro_precision": precision_score(y_test, predicted, average="macro", zero_division=0),
            "macro_recall": recall_score(y_test, predicted, average="macro", zero_division=0),
            "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
        }
        artifact = {
            "model": model,
            "feature_names": X.columns.tolist(),
            "classes": sorted(y.unique().tolist()),
            "input_modality": "wearable inertial sensor features",
            "test_participants": test_people,
        }
        joblib.dump(artifact, model_dir / f"fitness_{name}.joblib")
        results[name] = {
            **metrics,
            "classification_report": classification_report(y_test, predicted, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=sorted(y.unique())).tolist(),
            "model_path": str(model_dir / f"fitness_{name}.joblib"),
        }
        print(f"=== {name.upper()} ===")
        for metric, value in metrics.items():
            print(f"{metric.replace('_', ' ').title()}: {value:.4f}")
        print(results[name]["classification_report"])

    summary = {
        "dataset": "An Open, Labeled Dataset for Analysis and Assessment of Human Motion",
        "source": "https://github.com/andrebert/body-weight-exercises",
        "examples": int(len(X)),
        "participants": int(groups.nunique()),
        "activities": sorted(y.unique().tolist()),
        "features": int(X.shape[1]),
        "train_examples": int(len(train_idx)),
        "test_examples": int(len(test_idx)),
        "train_participants": train_people,
        "test_participants": test_people,
        "models": {
            name: {key: value for key, value in result.items() if key != "classification_report"}
            | {"classification_report": result["classification_report"]}
            for name, result in results.items()
        },
    }
    (model_dir / "fitness_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Exercise repetitions: {len(X)} | Participants: {groups.nunique()} | Activities: {y.nunique()}")
    print(f"Train participants ({len(train_people)}): {train_people}")
    print(f"Held-out test participants ({len(test_people)}): {test_people}")
    print(f"Training reps: {len(train_idx)} | Test reps: {len(test_idx)}")
    return results


def main():
    if not DATA.is_file():
        raise SystemExit("Run prepare_fitness_dataset.py first to prepare the exercise dataset.")
    train_models()


if __name__ == "__main__":
    main()
