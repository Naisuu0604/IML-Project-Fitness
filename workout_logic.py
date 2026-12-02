"""Exercise repetition logic and guided workout plan shared by camera modes."""

import numpy as np


GUIDED_PRESETS = {
    "Express": [
        ("Warmup", 30), ("Squat", 8), ("Jumping Jack", 12),
        ("Rest", 20), ("Squat", 8), ("Jumping Jack", 12), ("Cooldown", 30),
    ],
    "Balanced": [
        ("Warmup", 45), ("Squat", 12), ("Jumping Jack", 20),
        ("Rest", 20), ("Squat", 12), ("Jumping Jack", 20),
        ("Rest", 15), ("Squat", 10), ("Cooldown", 45),
    ],
    "Challenge": [
        ("Warmup", 60), ("Squat", 15), ("Jumping Jack", 25),
        ("Rest", 20), ("Squat", 15), ("Jumping Jack", 25),
        ("Rest", 20), ("Squat", 12), ("Jumping Jack", 20), ("Cooldown", 60),
    ],
}
GUIDED_SESSION = GUIDED_PRESETS["Balanced"]


def angle_degrees(a, b, c):
    """Return the angle ABC in degrees for three-dimensional pose points."""
    ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z], dtype=float)
    bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z], dtype=float)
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
        self.cue = "Get set. Find your stance."

    def update(self, result):
        if not result.pose_landmarks:
            self.cue = "Step back so your full body is visible"
            return None
        if self.exercise == "Squat":
            landmarks = result.pose_world_landmarks[0] if result.pose_world_landmarks else result.pose_landmarks[0]
            angle = average_visible_knee_angle(landmarks)
            if angle is None:
                self.cue = "Keep hips, knees, and ankles in view"
                return None
            if angle < 105:
                self.stage = "down"
                self.cue = "Strong depth. Drive up!"
            elif angle > 155:
                if self.stage == "down":
                    self.reps += 1
                    self.cue = "Rep locked in. Go again!"
                else:
                    self.cue = "Brace. Sit back and lower with control."
                self.stage = "up"
            else:
                self.cue = "Keep moving with control"
            return angle

        if self.exercise == "Jumping Jack":
            landmarks = result.pose_landmarks[0]
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            left_wrist, right_wrist = landmarks[15], landmarks[16]
            left_hip, right_hip = landmarks[23], landmarks[24]
            left_ankle, right_ankle = landmarks[27], landmarks[28]
            visible = min(
                point.visibility
                for point in (
                    left_shoulder,
                    right_shoulder,
                    left_wrist,
                    right_wrist,
                    left_hip,
                    right_hip,
                    left_ankle,
                    right_ankle,
                )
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
                self.cue = "Reach tall. Snap back together!"
            elif arms_down and feet_together:
                if self.stage == "open":
                    self.reps += 1
                    self.cue = "Rep locked in. Keep the pace!"
                else:
                    self.cue = "Jump wide. Reach overhead!"
                self.stage = "closed"
            else:
                self.cue = "Stay light on your feet. Keep your rhythm."
            return None
        return None


def format_time(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
