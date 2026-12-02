"""Collect labeled pose windows from a webcam for training the classifiers."""

import argparse
import csv
from pathlib import Path
import time

import cv2

from video_common import FEATURE_COUNT, WINDOW_FRAMES, create_pose_landmarker, detect_pose, draw_pose, summarize_window


OUTPUT = Path(__file__).parent / "data" / "video_samples.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["squat", "jumping_jack", "standing"],
        help="Activity labels in numeric-key order (default: squat jumping_jack standing)",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device number")
    args = parser.parse_args()
    if not 2 <= len(args.labels) <= 9:
        parser.error("Provide between 2 and 9 activity labels.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    file_exists = OUTPUT.exists() and OUTPUT.stat().st_size > 0
    feature_names = [f"f{i}" for i in range(FEATURE_COUNT)]
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Check camera permissions or try --camera 1.")

    selected_label = None
    recording = False
    clip = []
    last_timestamp = -1
    print("Keys: 1-9 select label, SPACE records a 30-frame sample, q quits.")
    print("Collect at least 20 samples per activity. Vary your position and speed a little.")
    print("Use a wide camera view and keep your full body visible.")

    try:
        with create_pose_landmarker() as detector, OUTPUT.open("a", newline="") as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(["activity", *feature_names])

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

                if recording and pose is not None:
                    clip.append(pose)
                    if len(clip) >= WINDOW_FRAMES:
                        writer.writerow([selected_label, *summarize_window(clip[:WINDOW_FRAMES]).tolist()])
                        csv_file.flush()
                        recording = False
                        clip = []
                        print(f"Saved a sample for {selected_label}.")

                label_line = "Select label with 1-9"
                if selected_label:
                    label_line = f"Label: {selected_label}"
                status = f"Recording pose frames: {len(clip)}/{WINDOW_FRAMES}" if recording else "SPACE = record sample"
                cv2.putText(frame, label_line, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, status, (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(frame, "Full body in view | q = quit", (16, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.imshow("Collect activity samples", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if ord("1") <= key <= ord("9"):
                    index = key - ord("1")
                    if index < len(args.labels):
                        selected_label = args.labels[index]
                        print(f"Selected {selected_label} (key {index + 1}).")
                elif key == ord(" ") and selected_label and not recording:
                    clip = []
                    recording = True
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Samples saved to {OUTPUT}")


if __name__ == "__main__":
    main()
