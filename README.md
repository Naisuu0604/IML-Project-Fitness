# Fitness Activity Classification and Camera Coach

This project addresses the problem statement **Fitness Activity Classification using KNN / Decision Tree**. It compares KNN and Decision Tree on six labeled bodyweight exercises and keeps the live webcam coach for repetition counting, guided sessions, and movement cues.

## What the project does

- Classifies six wearable-sensor exercise classes: bicycle crunch, crunch, jumping jack, lunge, mountain climber, and squat.
- Compares KNN with five neighbors and a Decision Tree with maximum depth eight on participant-held-out data.
- Offers a live laptop-camera coach with pose visualization, squat and jumping-jack counting, timed circuits, progress, and cues.
- Supports a separate camera activity classifier that can be trained on labeled clips supplied in the app.

The paper's reported scores describe the wearable sensor benchmark. The live coach uses the webcam; its rule-based repetition counter and the optional clip-trained camera classifier have not been validated with the benchmark scores.

## Run the fitness classifier

The participant ZIP files are in `data/body_weight_exercises/`. To reproduce the evaluation:

```bash
python prepare_fitness_dataset.py
python activity_classifier.py
```

The preparation script creates one row for each repetition with complete sensor values. Each row contains six summary statistics for each of three acceleration and three rotation axes, for 36 features total. The classifier script creates:

- `models/fitness_knn.joblib`
- `models/fitness_tree.joblib`
- `models/fitness_metrics.json`

The grouped split places each participant entirely in training or testing. It uses 17 people for training and six unseen people for the held-out evaluation.

## Run the camera coach

Install the dependencies and pose model if they are not already installed:

```bash
python3.14 -m venv .venv-video
source .venv-video/bin/activate
python -m pip install -r requirements.txt
python download_pose_model.py
```

Start the app:

```bash
streamlit run streamlit_app.py
```

Open **Live coach**, choose **Squat reps**, **Jumping jacks**, or **Guided circuit**, then start the camera and allow browser access. The guided workout offers Express, Balanced, and Challenge plans. Counts, progress, and coaching cues appear during the session.

## Train the optional camera activity model

In **Train camera model**, upload several short, labeled camera clips for each exercise and train KNN and Decision Tree on pose windows. Use different recordings for testing in **Video review**. The model works from pose features extracted from video, separate from the wearable sensor benchmark above.

## Dataset and references

The wearable benchmark uses the public [Body Weight Exercises dataset](https://github.com/andrebert/body-weight-exercises), which describes accelerometer and rotation recordings for bodyweight exercises from multiple participants. The archived files yielded 7,428 complete feature rows from 23 participants in this project's extraction. The repository describes 7,352 labeled repetitions, so the two counts should be reconciled in a future data audit. Push-ups and Russian twists are excluded because the repository marks them as not segmented and labeled.

Please cite the dataset and its accompanying research:

1. A. Ebert, C. Marouane, C. Ungnadner, and A. Klein, “An Open, Labeled Dataset for Analysis and Assessment of Human Motion,” MobiHealth 2017, pp. 99–106. https://doi.org/10.1007/978-3-319-98551-0_12.
2. A. Ebert et al., “Qualitative Assessment of Recurrent Human Motion,” EUSIPCO 2017, pp. 306–310. https://doi.org/10.23919/EUSIPCO.2017.8081218.

## Setup notes

- Keep the full body visible in the webcam for reliable pose landmarks.
- The webcam activity classifier needs labeled camera clips; the sensor model files are not used to classify camera video.
- The app runs locally. Camera frames are processed by the local app.
