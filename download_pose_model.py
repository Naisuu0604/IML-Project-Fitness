"""Download Google's lightweight MediaPipe Pose Landmarker model."""

from pathlib import Path
from urllib.request import urlretrieve


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_lite.task"


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        print(f"Pose model already exists: {MODEL_PATH}")
        return
    print("Downloading the lightweight pose model...")
    urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Saved pose model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
