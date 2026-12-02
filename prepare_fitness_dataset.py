"""Prepare one labeled feature row per segmented bodyweight exercise repetition."""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
ARCHIVES = ROOT / "data" / "body_weight_exercises"
OUT = ROOT / "data" / "fitness_repetitions.csv"
EXERCISES = {
    "bi": "bicycle_crunch",
    "cr": "crunch",
    "ha": "jumping_jack",
    "kn": "squat",
    "lu": "lunge",
    "mo": "mountain_climber",
}
LOCATION = "BL"
AXES = [f"{kind}-{axis}" for kind in ("acc", "rot") for axis in "xyz"]


def summarize(values):
    values = values[np.isfinite(values)]
    if values.size < 4:
        return None
    delta = np.diff(values)
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.min(values)),
        float(np.max(values)),
        float(np.sqrt(np.mean(values * values))),
        float(np.mean(np.abs(delta))) if delta.size else 0.0,
    ]


def main():
    rows = []
    for archive_path in sorted(ARCHIVES.glob("*.zip"), key=lambda p: int(p.stem)):
        participant = int(archive_path.stem)
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            for info_path in (n for n in names if n.endswith("/INFO")):
                parts = info_path.split("/")
                if len(parts) != 4:
                    continue
                _, exercise_code, set_name, _ = parts
                if exercise_code not in EXERCISES:
                    continue
                info = {}
                for line in archive.read(info_path).decode("utf-8", errors="ignore").splitlines():
                    if ":" in line:
                        key, value = line.split(":", 1)
                        info[key] = value
                try:
                    repetition_count = int(info.get("Repetitions", "0"))
                except ValueError:
                    continue
                sensor_dir = f"{parts[0]}/{exercise_code}/{set_name}/{LOCATION}"
                for rep in range(1, repetition_count + 1):
                    row = {"participant": participant, "activity": EXERCISES[exercise_code]}
                    complete = True
                    for channel in AXES:
                        member = f"{sensor_dir}/{channel}-{rep}"
                        if member not in names:
                            complete = False
                            break
                        values = np.fromstring(archive.read(member).decode("utf-8", errors="ignore"), sep=" ")
                        stats = summarize(values)
                        if stats is None:
                            complete = False
                            break
                        for stat_name, value in zip(("mean", "std", "min", "max", "rms", "mean_abs_delta"), stats):
                            row[f"{channel.replace('-', '_')}_{stat_name}"] = value
                    if complete:
                        rows.append(row)
    if not rows:
        raise SystemExit(f"No segmented samples found. Expected participant archives in {ARCHIVES}.")
    frame = pd.DataFrame(rows).sort_values(["participant", "activity"]).reset_index(drop=True)
    frame.to_csv(OUT, index=False)
    print(f"Saved {len(frame)} repetitions from {frame.participant.nunique()} participants to {OUT}")
    print(frame.groupby("activity").size().to_string())


if __name__ == "__main__":
    main()
