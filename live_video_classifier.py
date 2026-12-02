"""Predict a fitness activity continuously from a webcam."""

import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import joblib
import numpy as np

from video_common import WINDOW_FRAMES, create_pose_landmarker, detect_pose, draw_pose, summarize_window


MODEL_DIR = Path(__file__).parent / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("knn", "tree"), default="knn")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    model_path = MODEL_DIR / f"video_{args.model}.joblib"
    if not model_path.is_file():
        raise SystemExit(f"Trained model not found: {model_path}. Run train_video_model.py first.")
    model = joblib.load(model_path)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Check camera permissions or try --camera 1.")

    history = deque(maxlen=WINDOW_FRAMES)
    last_timestamp = -1
    last_prediction = "Gathering pose frames..."
    last_confidence = None
    last_update = 0
    print(f"Starting live {args.model.upper()} classifier. Press q in the video window to quit.")
    try:
        with create_pose_landmarker() as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read from webcam.")
                    break
                frame = cv2.flip(frame, 1)
                timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                result, pose = detect_pose(detector, frame, timestamp)
                draw_pose(frame, result)

                if pose is None:
                    history.clear()
                    last_prediction = "No full pose detected"
                    last_confidence = None
                else:
                    history.append(pose)
                    now = time.monotonic()
                    if len(history) == WINDOW_FRAMES and now - last_update >= 0.15:
                        features = summarize_window(history).reshape(1, -1)
                        last_prediction = str(model.predict(features)[0])
                        if hasattr(model, "predict_proba"):
                            last_confidence = float(np.max(model.predict_proba(features)))
                        last_update = now

                if len(history) < WINDOW_FRAMES and pose is not None:
                    title = f"Activity: gathering pose ({len(history)}/{WINDOW_FRAMES})"
                else:
                    title = f"Activity: {last_prediction}"
                    if last_confidence is not None:
                        title += f"  {last_confidence:.0%}"
                cv2.putText(frame, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 5)
                cv2.putText(frame, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"Model: {args.model.upper()} | q = quit", (16, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("Live fitness activity classification", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
