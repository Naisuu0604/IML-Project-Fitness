"""Live webcam exercise counter and guided workout session."""

from collections import deque
from pathlib import Path
import time

import cv2
import joblib
import numpy as np

from video_common import (
    WINDOW_FRAMES,
    create_pose_landmarker,
    detect_pose,
    draw_pose,
    summarize_window,
)


ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
GUIDED_SESSION = [
    ("Warmup", 30),
    ("Squat", 10),
    ("Rest", 25),
    ("Jumping Jack", 20),
    ("Rest", 25),
    ("Squat", 10),
    ("Cooldown", 30),
]


def angle_degrees(a, b, c):
    """Return the angle ABC in degrees for two-dimensional pose points."""
    ba = np.array([a.x - b.x, a.y - b.y], dtype=float)
    bc = np.array([c.x - b.x, c.y - b.y], dtype=float)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return None
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def average_visible_knee_angle(landmarks):
    angles = []
    for hip_i, knee_i, ankle_i in ((23, 25, 27), (24, 26, 28)):
        hip, knee, ankle = landmarks[hip_i], landmarks[knee_i], landmarks[ankle_i]
        if min(hip.visibility, knee.visibility, ankle.visibility) >= 0.5:
            angle = angle_degrees(hip, knee, ankle)
            if angle is not None:
                angles.append(angle)
    return float(np.mean(angles)) if angles else None


class RepCounter:
    def __init__(self):
        self.exercise = None
        self.stage = "ready"
        self.reps = 0
        self.cue = "Stand where your full body is visible"

    def select(self, exercise):
        self.exercise = exercise
        self.stage = "ready"
        self.reps = 0
        self.cue = "Get into position"

    def update(self, result):
        if not result.pose_landmarks:
            self.cue = "Step back so your full body is visible"
            return None
        landmarks = result.pose_landmarks[0]
        if self.exercise == "Squat":
            angle = average_visible_knee_angle(landmarks)
            if angle is None:
                self.cue = "Keep hips, knees, and ankles in view"
                return None
            if angle < 105:
                self.stage = "down"
                self.cue = "Good depth — stand tall"
            elif angle > 155:
                if self.stage == "down":
                    self.reps += 1
                    self.cue = "Nice squat!"
                else:
                    self.cue = "Bend your knees and lower with control"
                self.stage = "up"
            else:
                self.cue = "Keep moving with control"
            return angle

        if self.exercise == "Jumping Jack":
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            left_wrist, right_wrist = landmarks[15], landmarks[16]
            left_hip, right_hip = landmarks[23], landmarks[24]
            left_ankle, right_ankle = landmarks[27], landmarks[28]
            visible = min(
                point.visibility
                for point in (left_shoulder, right_shoulder, left_wrist, right_wrist, left_hip, right_hip, left_ankle, right_ankle)
            ) >= 0.5
            if not visible:
                self.cue = "Keep your arms and feet in frame"
                return None

            shoulders_y = (left_shoulder.y + right_shoulder.y) / 2
            arms_up = left_wrist.y < shoulders_y - 0.05 and right_wrist.y < shoulders_y - 0.05
            feet_width = abs(left_ankle.x - right_ankle.x)
            hips_width = abs(left_hip.x - right_hip.x)
            feet_apart = feet_width > max(0.22, hips_width * 1.6)
            arms_down = left_wrist.y > shoulders_y and right_wrist.y > shoulders_y
            feet_together = feet_width < max(0.18, hips_width * 1.25)

            if arms_up and feet_apart:
                self.stage = "open"
                self.cue = "Bring arms and feet back together"
            elif arms_down and feet_together:
                if self.stage == "open":
                    self.reps += 1
                    self.cue = "Nice jumping jack!"
                else:
                    self.cue = "Jump out and raise your arms"
                self.stage = "closed"
            else:
                self.cue = "Reach overhead and keep a steady rhythm"
            return None

        return None


def format_time(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Check camera permission or try changing the camera number.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    counter = RepCounter()
    free_mode = None
    session_active = False
    session_complete = False
    paused = False
    session_index = 0
    phase_started = time.monotonic()
    session_started = None
    session_pause_started = None
    total_paused = 0.0
    session_total_reps = 0
    pose_window = deque(maxlen=WINDOW_FRAMES)
    frame_number = 0
    last_timestamp = -1
    ml_models = {}
    for key in ("knn", "tree"):
        path = MODEL_DIR / f"video_{key}.joblib"
        if path.is_file():
            ml_models[key] = joblib.load(path)
    displayed_classification = "Train on labeled clips to enable ML activity label"
    displayed_model_name = "KNN"
    last_prediction_time = 0.0

    print("The camera window opens when this script runs.")
    print("Keys: 1 = squat counter | 2 = jumping-jack counter | 3 = guided workout")
    print("p = pause/resume | r = reset current exercise | m = menu | q = quit")

    try:
        with create_pose_landmarker() as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read a frame from the webcam.")
                    break
                frame = cv2.flip(frame, 1)
                timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                result, pose = detect_pose(detector, frame, timestamp)
                draw_pose(frame, result)
                now = time.monotonic()

                if pose is not None:
                    pose_window.append(pose)
                    frame_number += 1
                    if ml_models and len(pose_window) == WINDOW_FRAMES and now - last_prediction_time >= 0.4:
                        model = ml_models.get(displayed_model_name.lower(), next(iter(ml_models.values())))
                        features = summarize_window(pose_window).reshape(1, -1)
                        displayed_classification = str(model.predict(features)[0])
                        last_prediction_time = now
                else:
                    pose_window.clear()

                current_exercise = free_mode
                phase_target = None
                phase_name = None
                if session_active:
                    phase_name, phase_target = GUIDED_SESSION[session_index]
                    if phase_name in ("Warmup", "Rest", "Cooldown"):
                        remaining = phase_target - (now - phase_started)
                        if remaining <= 0:
                            session_index += 1
                            if session_index == len(GUIDED_SESSION):
                                session_active = False
                                session_complete = True
                            else:
                                phase_started = now
                                next_name, _ = GUIDED_SESSION[session_index]
                                if next_name != "Rest":
                                    counter.select(next_name)
                        current_exercise = None
                    else:
                        current_exercise = phase_name

                if not paused and current_exercise and result.pose_landmarks:
                    if counter.exercise != current_exercise:
                        counter.select(current_exercise)
                    previous_reps = counter.reps
                    knee_angle = counter.update(result)
                    if counter.reps > previous_reps and session_active:
                        session_total_reps += 1
                    if session_active and phase_target is not None and counter.reps >= phase_target:
                        session_index += 1
                        if session_index == len(GUIDED_SESSION):
                            session_active = False
                            session_complete = True
                        else:
                            phase_started = now
                            next_name, _ = GUIDED_SESSION[session_index]
                            if next_name != "Rest":
                                counter.select(next_name)
                elif not result.pose_landmarks and current_exercise:
                    counter.update(result)

                height, width = frame.shape[:2]
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (width, 210), (15, 20, 28), -1)
                frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
                white = (245, 245, 245)
                accent = (70, 220, 150)
                cv2.putText(frame, "FITNESS TRAINER", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, accent, 2)

                if free_mode is None and not session_active and not session_complete:
                    cv2.putText(frame, "Press 1 for Squats | 2 for Jumping Jacks", (22, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.72, white, 2)
                    cv2.putText(frame, "Press 3 to start the guided workout", (22, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.72, white, 2)
                elif session_complete:
                    cv2.putText(frame, "Workout complete — great work!", (22, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.85, accent, 2)
                    cv2.putText(frame, f"Total reps: {session_total_reps}", (22, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.72, white, 2)
                elif session_active:
                    phase_name, phase_target = GUIDED_SESSION[session_index]
                    elapsed = now - session_started - total_paused
                    cv2.putText(frame, f"Workout {format_time(elapsed)}  |  {session_index + 1}/{len(GUIDED_SESSION)}", (22, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, white, 2)
                    if phase_name in ("Warmup", "Rest", "Cooldown"):
                        remaining = max(0, phase_target - int(now - phase_started))
                        cv2.putText(frame, f"{phase_name.upper()}  {remaining}s", (22, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.95, accent, 2)
                        phase_cues = {
                            "Warmup": "Move gently and get ready",
                            "Rest": "Breathe and get ready for the next set",
                            "Cooldown": "Slow down and stretch gently",
                        }
                        cv2.putText(frame, phase_cues[phase_name], (22, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.62, white, 2)
                    else:
                        cv2.putText(frame, f"{phase_name}: {counter.reps}/{phase_target}", (22, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.9, accent, 2)
                        cv2.putText(frame, counter.cue, (22, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.62, white, 2)
                else:
                    elapsed = now - phase_started
                    cv2.putText(frame, f"{free_mode}: {counter.reps} reps  |  {format_time(elapsed)}", (22, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.78, accent, 2)
                    cv2.putText(frame, counter.cue, (22, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.68, white, 2)

                if paused:
                    cv2.putText(frame, "PAUSED", (width - 180, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 190, 255), 2)
                model_line = f"Activity model: {displayed_classification}" if ml_models else "Activity model: add labeled clips in the browser app"
                cv2.putText(frame, model_line[:75], (22, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, white, 1)
                cv2.putText(frame, "p pause | r reset | m menu | q quit", (22, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white, 1)
                cv2.imshow("Live Fitness Trainer", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("1"):
                    free_mode = "Squat"
                    session_active = session_complete = False
                    counter.select(free_mode)
                    phase_started = now
                elif key == ord("2"):
                    free_mode = "Jumping Jack"
                    session_active = session_complete = False
                    counter.select(free_mode)
                    phase_started = now
                elif key == ord("3"):
                    free_mode = None
                    session_active = True
                    session_complete = False
                    session_index = 0
                    session_started = now
                    phase_started = now
                    total_paused = 0.0
                    session_total_reps = 0
                    counter.select(GUIDED_SESSION[0][0])
                elif key == ord("p"):
                    paused = not paused
                    if session_active:
                        if paused:
                            session_pause_started = now
                        elif session_pause_started is not None:
                            total_paused += now - session_pause_started
                            phase_started += now - session_pause_started
                            session_pause_started = None
                elif key == ord("r") and counter.exercise:
                    counter.select(counter.exercise)
                    if session_active:
                        phase_started = now
                elif key == ord("m"):
                    free_mode = None
                    session_active = session_complete = False
                    counter = RepCounter()
                if ml_models and key == ord("k"):
                    displayed_model_name = "KNN"
                elif ml_models and key == ord("t"):
                    displayed_model_name = "TREE"
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
