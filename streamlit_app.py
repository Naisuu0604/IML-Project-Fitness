"""Browser app for training from labeled clips and classifying uploaded test videos."""

from collections import deque
import json
from pathlib import Path
import tempfile

import av
import joblib
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from train_video_model import train_models
from video_common import WINDOW_FRAMES, create_pose_landmarker, detect_pose, summarize_window
from webcam_trainer import WebWorkoutTrainer
from workout_logic import GUIDED_PRESETS


ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
SAMPLES = ROOT / "data" / "video_samples.csv"
MODEL_FILES = {
    "KNN": MODEL_DIR / "video_knn.joblib",
    "Decision Tree": MODEL_DIR / "video_tree.joblib",
}
WINDOW_STRIDE = 15


def extract_video_windows(video_path, progress=None):
    try:
        container = av.open(str(video_path))
        stream = container.streams.video[0]
    except Exception as exc:
        raise ValueError("The uploaded file could not be opened as a video.")

    fps = float(stream.average_rate) if stream.average_rate else 30.0
    if fps <= 0:
        fps = 30.0
    total_frames = stream.frames
    windows = []
    pose_window = deque(maxlen=WINDOW_FRAMES)
    valid_frames = 0
    frame_index = 0
    last_timestamp = -1

    try:
        with create_pose_landmarker() as detector:
            for decoded_frame in container.decode(video=0):
                frame = decoded_frame.to_ndarray(format="bgr24")
                timestamp = max(int(frame_index * 1000 / fps), last_timestamp + 1)
                last_timestamp = timestamp
                _, pose = detect_pose(detector, frame, timestamp)

                if pose is None:
                    pose_window.clear()
                    valid_frames = 0
                else:
                    pose_window.append(pose)
                    valid_frames += 1
                    if len(pose_window) == WINDOW_FRAMES and (valid_frames - WINDOW_FRAMES) % WINDOW_STRIDE == 0:
                        start_seconds = max(0.0, (frame_index - WINDOW_FRAMES + 1) / fps)
                        end_seconds = frame_index / fps
                        windows.append(
                            (round(start_seconds, 2), round(end_seconds, 2), summarize_window(pose_window))
                        )

                frame_index += 1
                if progress is not None and total_frames > 0 and frame_index % 10 == 0:
                    progress.progress(min(frame_index / total_frames, 1.0))
    finally:
        container.close()

    if progress is not None:
        progress.progress(1.0)
    if not windows:
        raise ValueError("No full-body pose windows were found. Try a clearer video with the person fully in frame.")
    return windows


def classify_video(video_path, model, progress):
    timeline = []
    for start_seconds, end_seconds, features in extract_video_windows(video_path, progress):
        row = features.reshape(1, -1)
        predicted = str(model.predict(row)[0])
        confidence = float(model.predict_proba(row).max()) if hasattr(model, "predict_proba") else None
        timeline.append(
            {
                "start (sec)": start_seconds,
                "end (sec)": end_seconds,
                "predicted activity": predicted,
                "model confidence": round(confidence, 3) if confidence is not None else None,
            }
        )
    return pd.DataFrame(timeline)


def uploaded_to_temp(video):
    suffix = Path(video.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(video.getvalue())
        return Path(temp_file.name)


def show_metrics(results):
    columns = st.columns(len(results))
    for column, (name, result) in zip(columns, results.items()):
        column.metric(f"{name.upper()} test accuracy", f"{result['accuracy']:.1%}")


@st.fragment(run_every="1s")
def show_live_progress(trainer, mode):
    state = trainer.snapshot()
    if mode == "Guided workout":
        if state["complete"]:
            st.success(f"Circuit complete · {state['total_reps']} reps · {format_elapsed(state['elapsed'])}")
        elif state["active"] and state["session_started"] is not None:
            phase = state["phase_name"]
            phase_number = state["plan_index"] + 1
            ratio = (state["plan_index"] + state["phase_fraction"]) / max(1, state["plan_length"])
            st.progress(min(1.0, ratio), text=f"Step {phase_number} of {state['plan_length']} · {phase}")
            metric_cols = st.columns(3)
            metric_cols[0].metric("Now", phase)
            metric_cols[1].metric("Reps", state["total_reps"])
            metric_cols[2].metric("Elapsed", format_elapsed(state["elapsed"]))
            st.caption(state["cue"])
        elif state["active"]:
            st.info("Circuit ready · start the camera and your timer begins with the first frame.")
        else:
            st.caption("Choose a circuit, then start when you are ready.")
    else:
        st.metric("Reps counted", state["reps"])
        st.caption(state["cue"])


def format_elapsed(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


st.set_page_config(page_title="FormFlow | Fitness Coach", page_icon="🏃", layout="wide")
st.markdown(
    """
    <style>
    :root { --ink:#eef3ff; --muted:#9aa9c2; --panel:#111c30; --line:#263650; --mint:#66e3bf; --blue:#7da7ff; }
    .stApp { background: radial-gradient(ellipse at 8% 0%, #152543 0, #0a1221 40%, #080e19 75%); color:var(--ink); }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stAppDeployButton"] { display:none; }
    [data-testid="stMainBlockContainer"] { max-width:1360px; padding:1.3rem 2.4rem 3rem; }
    [data-testid="stMarkdownContainer"] p { color:#b7c3d8; }
    .ff-brand { display:flex; align-items:center; gap:13px; margin:0 0 1.8rem; padding-right:44px; box-sizing:border-box; }
    .ff-mark { width:42px; height:42px; border-radius:14px; display:grid; place-items:center; color:#06141b; font-weight:900; background:linear-gradient(145deg,#83f4ce,#43c8bd); box-shadow:0 8px 28px #45d5bb33; }
    .ff-name { color:#f3f7ff; font-size:18px; font-weight:800; letter-spacing:.12em; line-height:1.05; }
    .ff-name span { color:var(--mint); }
    .ff-name small { display:block; color:#8293ad; font-size:9px; font-weight:700; letter-spacing:.2em; margin-top:6px; }
    .ff-local { margin-left:auto; border:1px solid #2b4352; border-radius:999px; padding:8px 13px; color:#a8c6c4; font-size:11px; letter-spacing:.08em; background:#0d1a24; }
    .ff-local i { color:var(--mint); font-style:normal; padding-right:6px; }
    .ff-hero { display:flex; align-items:center; justify-content:space-between; gap:24px; padding:25px 30px 28px; border:1px solid #253650; border-radius:24px; background:linear-gradient(115deg,#14233b 0%,#101b2d 55%,#102428 100%); box-shadow:0 18px 55px #0003; margin-bottom:24px; }
    .ff-kicker { color:var(--mint); font-size:10px; font-weight:800; letter-spacing:.2em; text-transform:uppercase; }
    .ff-hero h1 { margin:9px 0 9px; color:#f5f7ff; font-size:clamp(28px,4vw,44px); line-height:1.07; letter-spacing:-.04em; }
    .ff-hero h1 em { color:var(--mint); font-style:normal; }
    .ff-hero p { max-width:650px; margin:0; color:#a9b8cf; font-size:14px; }
    .ff-hero-stat { min-width:170px; padding:15px 18px; border:1px solid #314754; border-radius:17px; background:#0c1a26aa; }
    .ff-hero-stat strong { display:block; color:#e8fff8; font-size:22px; }
    .ff-hero-stat span { color:#91a6b6; font-size:10px; letter-spacing:.11em; text-transform:uppercase; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #263650; }
    [data-testid="stTabs"] [data-baseweb="tab"] { height:46px; padding:0 16px; color:#9baac1; border-radius:12px 12px 0 0; }
    [data-testid="stTabs"] [aria-selected="true"] { color:#f4f8ff !important; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:var(--mint); height:3px; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color:#293951 !important; border-radius:18px !important; background:linear-gradient(145deg,#121e31,#0e1929); }
    [data-testid="stSelectbox"] label, [data-testid="stTextInput"] label, [data-testid="stFileUploader"] label { color:#d9e3f3 !important; font-weight:650; }
    [data-testid="stFileUploader"] section { border:1px dashed #456079; background:#101b2b; border-radius:14px; }
    [data-testid="stMetric"] { background:#101b2b; border:1px solid #283951; padding:13px 15px; border-radius:15px; }
    [data-testid="stMetricLabel"] { color:#91a3bd; }
    [data-testid="stMetricValue"] { color:#eef7ff; }
    .stButton > button[kind="primary"] { background:linear-gradient(110deg,#71e6c4,#48c9c2); color:#06201e; border:0; border-radius:12px; font-weight:800; }
    .stButton > button { border-radius:12px; border-color:#3a506c; color:#e6edf8; }
    .ff-card-title { color:#f0f5ff; font-weight:750; font-size:17px; margin-bottom:4px; }
    .ff-card-copy { color:#98a9c1; font-size:12px; line-height:1.5; margin-bottom:14px; }
    .ff-chip { display:inline-block; padding:6px 10px; border:1px solid #315254; border-radius:999px; color:#99eed5; background:#0b2328; font-size:10px; font-weight:750; letter-spacing:.08em; }
    .ff-tip { border:1px solid #2a4151; border-radius:15px; background:#101c2b; padding:13px 15px; color:#a9b9cf; font-size:12px; line-height:1.45; height:100%; }
    .ff-tip b { display:block; color:#e5f3ef; margin-bottom:4px; font-size:12px; }
    .ff-plan { display:flex; flex-direction:column; gap:9px; margin:12px 0 2px; }
    .ff-plan > div { display:flex; align-items:flex-start; gap:10px; padding:10px 11px; border:1px solid #25384e; border-radius:12px; background:#0c1725; }
    .ff-plan > div > b { display:grid; place-items:center; flex:0 0 25px; width:25px; height:25px; border-radius:8px; color:#071c1a; background:linear-gradient(145deg,#83f4ce,#43c8bd); font-size:10px; }
    .ff-plan span strong { display:block; color:#eaf2ff; font-size:12px; }
    .ff-plan span small { display:block; color:#91a3bd; font-size:10px; line-height:1.35; margin-top:3px; }
    @media (max-width:760px) { [data-testid="stMainBlockContainer"] { padding:1rem .8rem 2rem; } .ff-hero { padding:20px; } .ff-hero-stat { display:none; } }
    </style>
    <div class="ff-brand"><div class="ff-mark">F</div><div class="ff-name">FORM<span>FLOW</span><small>AI FITNESS COACH</small></div><div class="ff-local"><i>●</i> PRIVATE · RUNS LOCALLY</div></div>
    <div class="ff-hero"><div><div class="ff-kicker">TRAIN WITH YOUR CAMERA</div><h1>Move with confidence.<br><em>Track every rep.</em></h1><p>Live pose coaching, guided workout sessions, and activity models in one place. Your camera stream stays on this laptop.</p></div><div class="ff-hero-stat"><strong>01 / 03</strong><span>Live coach · Train · Review</span></div></div>
    """,
    unsafe_allow_html=True,
)
live_tab, benchmark_tab, train_tab, test_tab = st.tabs(["✦  Live coach", "▥  Fitness ML", "＋  Train camera model", "▶  Video review"])

with live_tab:
    live_head, live_badge = st.columns([0.78, 0.22])
    with live_head:
        st.markdown("### Build your workout")
        st.markdown("Pick a movement, choose your challenge, then train with live rep counting and coaching cues.")
    with live_badge:
        st.markdown('<div style="text-align:right;padding-top:14px"><span class="ff-chip">LIVE COACH · LOCAL</span></div>', unsafe_allow_html=True)
    if "web_trainer" not in st.session_state:
        st.session_state.web_trainer = WebWorkoutTrainer()
    trainer = st.session_state.web_trainer
    trainer.refresh_models()
    camera_col, control_col = st.columns([1.35, 1], gap="large")
    with control_col:
        with st.container(border=True):
            st.markdown('<div class="ff-card-title">1 · Choose your focus</div><div class="ff-card-copy">Select a movement to count or let the coach lead a full circuit.</div>', unsafe_allow_html=True)
            focus = st.radio("Workout focus", ["Squat reps", "Jumping jacks", "Guided circuit"], horizontal=True, label_visibility="collapsed", key="workout_focus")
            mode = {"Squat reps": "Squat counter", "Jumping jacks": "Jumping-jack counter", "Guided circuit": "Guided workout"}[focus]
            preset = "Balanced"
            if mode == "Guided workout":
                st.markdown('<div class="ff-card-title" style="margin-top:14px">2 · Set your challenge</div>', unsafe_allow_html=True)
                preset_labels = ["Express · 3 min", "Balanced · 5 min", "Challenge · 7 min"]
                selected_preset = st.radio("Circuit length", preset_labels, horizontal=True, label_visibility="collapsed", index=1, key="circuit_preset")
                preset = selected_preset.split(" · ")[0]
            trainer.configure(mode, preset)

            if mode == "Guided workout":
                plan = GUIDED_PRESETS[preset]
                timed_seconds = sum(target for name, target in plan if name in {"Warmup", "Rest", "Cooldown"})
                rep_target = sum(target for name, target in plan if name not in {"Warmup", "Rest", "Cooldown"})
                metric_cols = st.columns(3)
                metric_cols[0].metric("Circuit", preset)
                metric_cols[1].metric("Work target", f"{rep_target} reps")
                metric_cols[2].metric("Recovery", f"{timed_seconds}s")
                st.markdown('<div class="ff-card-copy">Your session clock starts when the first camera frame arrives.</div>', unsafe_allow_html=True)
                snapshot = trainer.snapshot()
                if snapshot["complete"]:
                    button_label = "Run it again"
                    primary = st.button(button_label, type="primary", use_container_width=True, key="restart_guided")
                    if primary:
                        trainer.restart()
                        st.rerun()
                elif snapshot["active"]:
                    if st.button("Restart circuit", use_container_width=True, key="restart_guided_active"):
                        trainer.restart()
                        st.rerun()
                else:
                    if st.button("Start circuit", type="primary", use_container_width=True, key="start_guided"):
                        trainer.start_session()
                        st.rerun()
                st.markdown("**Circuit plan**")
                plan_rows = []
                for i, (name, target) in enumerate(plan, start=1):
                    if name in {"Warmup", "Rest", "Cooldown"}:
                        detail = f"{target} sec"
                    else:
                        detail = f"{target} reps"
                    plan_rows.append(f'<div><b>{i:02}</b><span><strong>{name}</strong><small>{detail}</small></span></div>')
                st.markdown(f'<div class="ff-plan">{"".join(plan_rows)}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="ff-tip"><b>How to get a clean count</b>Keep your full body in frame. For squats, place the laptop near hip height and turn slightly side-on. For jumping jacks, leave room above your head and around your feet.</div>', unsafe_allow_html=True)
                if st.button("Reset rep count", use_container_width=True, key="reset_counter"):
                    trainer.restart()
                    st.rerun()
            st.markdown("#### Live progress")
            show_live_progress(trainer, mode)

    with camera_col:
        with st.container(border=True):
            st.markdown('<div class="ff-card-title">2 · Start your camera</div><div class="ff-card-copy">Allow browser access, stand back until your full body is visible, then follow the cues over the video.</div>', unsafe_allow_html=True)
            webrtc_streamer(
                key="fitness_webcam_trainer",
                video_frame_callback=trainer.process_frame,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
                on_video_ended=trainer.close,
            )

with benchmark_tab:
    st.markdown("### Fitness activity classification")
    st.markdown("KNN and Decision Tree results on labeled bodyweight exercise repetitions, evaluated on participants held out from training.")
    metrics_path = MODEL_DIR / "fitness_metrics.json"
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as metrics_file:
            benchmark = json.load(metrics_file)
        info_cols = st.columns(4)
        info_cols[0].metric("Exercise reps", f"{benchmark['examples']:,}")
        info_cols[1].metric("Participants", benchmark["participants"])
        info_cols[2].metric("Exercise classes", len(benchmark["activities"]))
        info_cols[3].metric("Sensor features", benchmark["features"])
        rows = []
        for key, label in (("knn", "KNN"), ("tree", "Decision Tree")):
            score = benchmark["models"][key]
            rows.append({
                "Classifier": label,
                "Accuracy": score["accuracy"],
                "Macro precision": score["macro_precision"],
                "Macro recall": score["macro_recall"],
                "Macro F1": score["macro_f1"],
            })
        score_frame = pd.DataFrame(rows).set_index("Classifier")
        st.dataframe(score_frame.style.format("{:.1%}"), use_container_width=True)
        st.bar_chart(score_frame[["Accuracy", "Macro F1"]], y_label="Score")
        st.markdown("**Recognized exercises**  " + " · ".join(name.replace("_", " ").title() for name in benchmark["activities"]))
        st.caption(f"Training: {benchmark['train_examples']:,} reps from {len(benchmark['train_participants'])} people. Test: {benchmark['test_examples']:,} reps from {len(benchmark['test_participants'])} unseen people. The split keeps each participant on one side only.")
        with st.expander("Per-exercise scores and confusion matrix"):
            selected_benchmark = st.selectbox("Classifier report", ["KNN", "Decision Tree"])
            model_key = "knn" if selected_benchmark == "KNN" else "tree"
            st.code(benchmark["models"][model_key]["classification_report"], language="text")
            matrix = pd.DataFrame(
                benchmark["models"][model_key]["confusion_matrix"],
                index=benchmark["activities"],
                columns=benchmark["activities"],
            )
            st.caption("Confusion matrix: rows are actual activities; columns are predicted activities.")
            st.dataframe(matrix, use_container_width=True)
    else:
        st.info("Prepare the included exercise dataset and run activity_classifier.py to generate the held-out benchmark results.")

    with st.container(border=True):
        st.markdown('<div class="ff-card-title">Keep coaching in the loop</div><div class="ff-card-copy">The benchmark classifies wearable motion-sensor repetitions. The live coach keeps using your laptop camera for pose tracking, squat and jumping-jack counts, guided circuits, and feedback cues. Train the separate camera activity model with labeled video clips in the next tab to show learned webcam activity labels during a session.</div>', unsafe_allow_html=True)

with train_tab:
    st.markdown("### Train the camera activity model")
    st.markdown("Add labeled movement clips, then train KNN and Decision Tree on pose windows for live camera predictions.")
    st.markdown('<div class="ff-tip"><b>Good training clips</b>Use several 3–5 second clips per activity. Keep the whole person in frame and include at least two different activities.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="ff-card-title">1 · Choose activity labels</div><div class="ff-card-copy">Use the same label for clips that show the same movement.</div>', unsafe_allow_html=True)
        label_text = st.text_input("Activity labels, separated by commas", "squat, jumping_jack, standing")
        labels = [label.strip() for label in label_text.split(",") if label.strip()]
        training_videos = st.file_uploader(
            "2 · Upload training clips",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            accept_multiple_files=True,
            max_upload_size=500,
            key="training_videos",
            help="Use several clips for every activity. Keep the full body visible.",
        )
    training_labels = []
    for index, video in enumerate(training_videos):
        chosen = st.selectbox(
            f"Activity in {video.name}", labels or ["Add activity labels above"], key=f"training_label_{index}"
        )
        training_labels.append(chosen)
        with st.expander(f"Preview {video.name}"):
            st.video(video.getvalue())

    add_and_train = st.button(
        "Extract poses and train both models",
        type="primary",
        disabled=not training_videos or len(labels) < 2,
        use_container_width=True,
    )
    has_saved_rows = False
    saved_counts = pd.Series(dtype="int64")
    if SAMPLES.is_file():
        try:
            saved_data = pd.read_csv(SAMPLES)
            has_saved_rows = not saved_data.empty
            if has_saved_rows and "activity" in saved_data:
                saved_counts = saved_data["activity"].value_counts()
        except (OSError, pd.errors.ParserError):
            has_saved_rows = False
    train_existing = False
    if has_saved_rows:
        st.markdown("#### Your saved pose examples")
        st.caption("  ·  ".join(f"{name}: {count} windows" for name, count in saved_counts.items()))
        ready_to_train = len(saved_counts) >= 2 and saved_counts.min() >= 4
        if ready_to_train:
            train_existing = st.button("Train from already collected samples")
        else:
            st.info("Add clips for at least two activities, with four or more pose windows per activity, before training.")

    if add_and_train:
        new_rows = []
        failed = False
        for video, label in zip(training_videos, training_labels):
            st.write(f"Processing {video.name} as **{label}**")
            progress = st.progress(0, text="Extracting pose windows...")
            temp_path = uploaded_to_temp(video)
            try:
                windows = extract_video_windows(temp_path, progress)
                for _, _, features in windows:
                    new_rows.append({"activity": label, **{f"f{i}": value for i, value in enumerate(features)}})
            except Exception as exc:
                st.error(f"Could not process {video.name}: {exc}")
                failed = True
                break
            finally:
                temp_path.unlink(missing_ok=True)

        if new_rows and not failed:
            SAMPLES.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(new_rows).to_csv(SAMPLES, mode="a", header=not SAMPLES.exists(), index=False)
            st.success(f"Added {len(new_rows)} labeled pose windows.")
            try:
                show_metrics(train_models(SAMPLES, MODEL_DIR))
            except Exception as exc:
                st.error(f"Training did not finish: {exc}")

    if train_existing:
        try:
            show_metrics(train_models(SAMPLES, MODEL_DIR))
        except Exception as exc:
            st.error(f"Training did not finish: {exc}")

with test_tab:
    st.markdown("### See what the models recognize")
    st.markdown("Upload a workout clip to get movement predictions across the video, then inspect or download the results.")
    available_models = [name for name, path in MODEL_FILES.items() if path.is_file()]
    test_controls, test_tip = st.columns([1.4, 0.8], gap="large")
    with test_controls:
        with st.container(border=True):
            st.markdown('<div class="ff-card-title">Video review</div><div class="ff-card-copy">Choose a trained model and upload a clip to analyze.</div>', unsafe_allow_html=True)
            if not available_models:
                st.info("Train a model in the **Train models** tab to enable video review.")
                selected_model = None
            else:
                selected_model = st.selectbox("Classification model", available_models)
            uploaded_video = st.file_uploader(
                "Upload a testing video",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                max_upload_size=500,
                key="testing_video",
                help="For best results, keep the whole person visible and use a camera view similar to the training clips.",
            )
    with test_tip:
        st.markdown('<div class="ff-tip"><b>Improve predictions</b>Use a clear, well-lit clip with the full body visible. Similar camera angle and lighting to your training clips usually give better results.</div>', unsafe_allow_html=True)

    if uploaded_video is not None:
        st.video(uploaded_video.getvalue())
        if available_models and st.button("Analyze video", type="primary"):
            model = joblib.load(MODEL_FILES[selected_model])
            progress = st.progress(0, text="Analyzing pose and activity...")
            temp_path = uploaded_to_temp(uploaded_video)
            try:
                timeline = classify_video(temp_path, model, progress)
                st.success(f"Classified {len(timeline)} video sections with {selected_model}.")
                st.subheader("Activity predictions")
                st.dataframe(timeline, use_container_width=True, hide_index=True)
                counts = timeline["predicted activity"].value_counts().rename("sections")
                st.subheader("Predicted activity by video section")
                st.bar_chart(counts)
                st.download_button(
                    "Download predictions as CSV",
                    timeline.to_csv(index=False),
                    file_name="activity_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(str(exc))
            finally:
                temp_path.unlink(missing_ok=True)
