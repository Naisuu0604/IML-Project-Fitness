"""Browser-WebRTC trainer state and per-frame pose processing."""

from collections import deque
from pathlib import Path
import threading
import time

import av
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from workout_logic import GUIDED_PRESETS, GUIDED_SESSION, RepCounter, format_time
from video_common import WINDOW_FRAMES, create_pose_landmarker, detect_pose, draw_pose, summarize_window


ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
TIMED_PHASES = {"Warmup", "Rest", "Cooldown"}


class WebWorkoutTrainer:
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "Squat counter"
        self.counter = RepCounter()
        self.counter.select("Squat")
        self.plan_index = 0
        self.session_preset = "Balanced"
        self.session_plan = list(GUIDED_SESSION)
        self.phase_started = time.monotonic()
        self.session_started = None
        self.session_active = False
        self.session_complete = False
        self.session_total_reps = 0
        self.detector = None
        self.pose_window = deque(maxlen=WINDOW_FRAMES)
        self.last_timestamp = -1
        self.last_prediction_time = 0.0
        self.prediction = "Train labeled clips to enable ML labels"
        self.models = {}
        self.model_mtimes = {}
        self.refresh_models()

    def refresh_models(self):
        models = {}
        mtimes = {}
        for name in ("knn", "tree"):
            path = MODEL_DIR / f"video_{name}.joblib"
            if path.is_file():
                mtime = path.stat().st_mtime
                if self.model_mtimes.get(name) == mtime and name in self.models:
                    models[name] = self.models[name]
                else:
                    models[name] = joblib.load(path)
                mtimes[name] = mtime
        self.models = models
        self.model_mtimes = mtimes

    def configure(self, mode, session_preset="Balanced"):
        with self.lock:
            preset_plan = list(GUIDED_PRESETS.get(session_preset, GUIDED_SESSION))
            if self.mode != mode or self.session_preset != session_preset or self.session_plan != preset_plan:
                self.mode = mode
                self.session_preset = session_preset
                self.session_plan = preset_plan
                self.counter = RepCounter()
                self.session_active = False
                self.session_complete = False
                self.session_total_reps = 0
                self.plan_index = 0
                self.phase_started = time.monotonic()
                self.session_started = None
                if mode == "Squat counter":
                    self.counter.select("Squat")
                elif mode == "Jumping-jack counter":
                    self.counter.select("Jumping Jack")
                else:
                    self.counter.select(self.session_plan[0][0])

    def start_session(self):
        with self.lock:
            if self.mode == "Guided workout" and not self.session_active:
                self.plan_index = 0
                self.phase_started = time.monotonic()
                self.session_started = None
                self.session_active = True
                self.session_complete = False
                self.session_total_reps = 0
                self.counter.select(self.session_plan[0][0])

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            safe_index = min(self.plan_index, len(self.session_plan) - 1)
            phase_name, phase_target = self.session_plan[safe_index]
            elapsed = now - self.session_started if self.session_started is not None else 0.0
            phase_elapsed = now - self.phase_started
            phase_fraction = (
                min(1.0, phase_elapsed / phase_target)
                if phase_name in TIMED_PHASES and phase_target
                else min(1.0, self.counter.reps / phase_target) if phase_target else 0.0
            )
            return {
                "mode": self.mode,
                "preset": self.session_preset,
                "active": self.session_active,
                "complete": self.session_complete,
                "session_started": self.session_started,
                "plan_index": safe_index,
                "plan_length": len(self.session_plan),
                "phase_name": phase_name,
                "phase_target": phase_target,
                "phase_fraction": phase_fraction,
                "reps": self.counter.reps,
                "total_reps": self.session_total_reps,
                "elapsed": elapsed,
                "cue": self.counter.cue,
            }

    def restart(self):
        with self.lock:
            self.counter = RepCounter()
            self.plan_index = 0
            self.phase_started = time.monotonic()
            self.session_started = None
            self.session_active = self.mode == "Guided workout"
            self.session_complete = False
            self.session_total_reps = 0
            if self.mode == "Squat counter":
                self.counter.select("Squat")
            elif self.mode == "Jumping-jack counter":
                self.counter.select("Jumping Jack")
            else:
                self.counter.select(self.session_plan[0][0])

    def _advance_phase(self, now):
        self.plan_index += 1
        if self.plan_index >= len(self.session_plan):
            self.session_active = False
            self.session_complete = True
            return
        self.phase_started = now
        next_name, _ = self.session_plan[self.plan_index]
        if next_name not in TIMED_PHASES:
            self.counter.select(next_name)

    def _draw_status(self, image, now):
        height, width = image.shape[:2]
        pil_image = Image.fromarray(image[:, :, ::-1]).convert("RGBA")
        overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle((0, 0, width, 175), fill=(15, 20, 28, 190))
        pil_image = Image.alpha_composite(pil_image, overlay)
        draw = ImageDraw.Draw(pil_image)
        title_font = ImageFont.load_default(size=20)
        main_font = ImageFont.load_default(size=17)
        small_font = ImageFont.load_default(size=14)
        accent, white = (70, 220, 150), (245, 245, 245)
        draw.text((18, 13), "FITNESS TRAINER", font=title_font, fill=accent)

        if self.session_complete:
            draw.text((18, 58), f"SESSION COMPLETE  |  {self.session_total_reps} REPS", font=main_font, fill=accent)
            cue = "Strong finish. Take a breath and reset when ready."
        elif self.mode == "Guided workout" and not self.session_active:
            draw.text((18, 58), f"{self.session_preset.upper()} CIRCUIT  |  {len(self.session_plan)} STEPS", font=main_font, fill=white)
            cue = "Set your space, then start when you are ready."
        elif self.mode == "Guided workout" and self.session_active:
            phase_name, phase_target = self.session_plan[self.plan_index]
            elapsed = now - self.session_started
            draw.text((18, 53), f"SESSION  {format_time(elapsed)}  |  STEP {self.plan_index + 1}/{len(self.session_plan)}", font=main_font, fill=white)
            if phase_name in TIMED_PHASES:
                remaining = max(0, phase_target - int(now - self.phase_started))
                draw.text((18, 88), f"{phase_name.upper()}  {remaining}s", font=main_font, fill=accent)
                cue = {
                    "Warmup": "Build your rhythm. Get ready to work.",
                    "Rest": "Recover. Breathe in, then reset for the next set.",
                    "Cooldown": "Ease your pace and bring your breathing down.",
                }[phase_name]
            else:
                draw.text((18, 88), f"{phase_name}: {self.counter.reps}/{phase_target}", font=main_font, fill=accent)
                cue = self.counter.cue
        else:
            exercise = self.counter.exercise or self.mode
            draw.text((18, 62), f"{exercise}: {self.counter.reps} reps", font=main_font, fill=accent)
            cue = self.counter.cue

        draw.text((18, 127), cue[:80], font=small_font, fill=white)
        if self.models:
            draw.text((18, height - 25), f"ACTIVITY  {self.prediction}"[:85], font=small_font, fill=white)
        return np.asarray(pil_image.convert("RGB"))[:, :, ::-1].copy()

    def process_frame(self, frame):
        image = frame.to_ndarray(format="bgr24")
        now = time.monotonic()
        if self.detector is None:
            self.detector = create_pose_landmarker()
        timestamp = max(int(now * 1000), self.last_timestamp + 1)
        self.last_timestamp = timestamp
        result, pose = detect_pose(self.detector, image, timestamp)
        draw_pose(image, result)

        with self.lock:
            if self.mode == "Guided workout" and self.session_active and self.session_started is None:
                self.session_started = now
                self.phase_started = now
            if pose is None:
                self.pose_window.clear()
                if self.mode != "Guided workout" or (self.session_active and self.session_plan[self.plan_index][0] not in TIMED_PHASES):
                    self.counter.update(result)
            else:
                self.pose_window.append(pose)
                if self.models and len(self.pose_window) == WINDOW_FRAMES and now - self.last_prediction_time >= 0.4:
                    model = self.models.get("knn", next(iter(self.models.values())))
                    features = summarize_window(self.pose_window).reshape(1, -1)
                    self.prediction = str(model.predict(features)[0])
                    self.last_prediction_time = now

                if self.mode == "Guided workout" and self.session_active:
                    phase_name, phase_target = self.session_plan[self.plan_index]
                    if phase_name not in TIMED_PHASES:
                        previous_reps = self.counter.reps
                        self.counter.update(result)
                        if self.counter.reps > previous_reps:
                            self.session_total_reps += 1
                        if self.counter.reps >= phase_target:
                            self._advance_phase(now)
                elif self.mode != "Guided workout":
                    self.counter.update(result)

            if self.mode == "Guided workout" and self.session_active:
                phase_name, phase_target = self.session_plan[self.plan_index]
                if phase_name in TIMED_PHASES and now - self.phase_started >= phase_target:
                    self._advance_phase(now)

            image = self._draw_status(image, now)

        output = av.VideoFrame.from_ndarray(image, format="bgr24")
        output.pts = frame.pts
        if frame.time_base is not None:
            output.time_base = frame.time_base
        return output

    def close(self):
        with self.lock:
            if self.detector is not None:
                self.detector.close()
                self.detector = None
