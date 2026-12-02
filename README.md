# AI Classroom Attention & Behavior Analysis System

A modular, local-first Python 3.12 computer vision system for analyzing live or recorded classroom video to produce real-time student attendance, facial emotion engagement scores, head-pose & gaze tracking, drowsiness/blink detection, temporal behavior classification, interactive Streamlit monitoring, and Pandas CSV reports.

---

## Architecture & Pipeline Modules

| Stage | Module | Implementation |
| --- | --- | --- |
| 1. Video Acquisition | `modules/video_acquisition.py` | OpenCV `VideoCapture` supporting webcam (`0`), RTSP streams (`rtsp://...`) with reconnect retry, and local video files. |
| 2. Frame Extraction | `modules/frame_extractor.py` | Configurable target FPS sampling via frame stride (recorded video) or wall-clock intervals (live streams). |
| 3. Preprocessing | `modules/preprocessing.py` | Aspect-preserving resize, Gaussian blur denoising, LAB-space CLAHE illumination normalization, and `[0, 1]` normalization. |
| 4. Face Detection & Tracking | `modules/face_detector_tracker.py` | OpenCV YuNet (`cv2.FaceDetectorYN`) with automatic Haar Cascade fallback + `CentroidTracker` for persistent track IDs. |
| 5A. Face Recognition | `modules/face_recognizer.py` | OpenCV LBPH (`cv2.face.LBPHFaceRecognizer_create`) with local roster persistence and `enroll_student.py`. |
| 5B. Emotion & Engagement | `modules/emotion_analyzer.py` | Scale-invariant facial landmark features (+ optional MediaPipe blendshapes) classified into `happy`, `neutral`, `sad`, `focused` + engagement score. |
| 5C. Head Pose & Gaze | `modules/head_pose_gaze.py` | MediaPipe Face Landmarker (`FaceLandmarker` Tasks API with `FaceMesh` fallback), `cv2.solvePnP` (yaw/pitch/roll), iris gaze deviation, and Eye Aspect Ratio (EAR) blink/drowsiness detection. |
| 6 & 7. Classifier & Aggregation | `modules/attention_classifier.py`, `modules/pipeline.py` | Scikit-learn `RandomForestClassifier` trained via `train_classifier.py` + `TemporalWindowAggregator` over configurable time windows (`engaged`, `distracted`, `drowsy`, `idle`). |
| 8. Dashboard | `dashboard/app.py` | Streamlit live monitor, video upload runner, per-student status table, Plotly trend charts, drowsiness/distraction alerts, and CSV export. |
| 9. Reports | `modules/reporting.py` | Pandas session/daily attendance reports and per-student/class-wide attention & behavior trend CSVs. |

---

## Folder Structure

```text
AI Classroom Attention & Behavior Analysis System/
├── config.py                     # Centralized thresholds, FPS, paths, privacy, logging
├── main.py                       # CLI runner for webcam, RTSP, or video files
├── enroll_student.py             # Student face capture/import & LBPH training
├── train_classifier.py           # Synthetic sample data generator & Random Forest trainer
├── download_models.py            # Pre-trained YuNet & MediaPipe Face Landmarker downloader
├── requirements.txt
├── README.md
├── modules/
│   ├── __init__.py
│   ├── video_acquisition.py
│   ├── frame_extractor.py
│   ├── preprocessing.py
│   ├── face_detector_tracker.py
│   ├── face_recognizer.py
│   ├── emotion_analyzer.py
│   ├── head_pose_gaze.py
│   ├── attention_classifier.py
│   ├── pipeline.py
│   └── reporting.py
├── dashboard/
│   ├── __init__.py
│   └── app.py                    # Streamlit dashboard
├── tests/                        # Pytest unit & integration tests
├── models/                       # Local downloaded/trained models (created at runtime)
├── data/                         # Local student crops & sample datasets (created at runtime)
├── outputs/                      # Live state JSON & Pandas CSV reports (created at runtime)
└── logs/                         # Application logs (created at runtime)
```

---

## Windows Setup Instructions (Python 3.12)

### 1. Create and Activate a Virtual Environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Windows Architecture Notes (x64 vs. ARM64)

- **Windows x64 (`AMD64`)**: All packages in `requirements.txt` (`opencv-contrib-python`, `mediapipe`, `scikit-learn`, `pandas`, `streamlit`) provide prebuilt Python 3.12 wheels on PyPI and install directly via `python -m pip install -r requirements.txt`.
- **Windows on ARM (`ARM64` / Snapdragon X)**:
  - Native `win_arm64` Python 3.12 builds may not find prebuilt PyPI wheels for `mediapipe` or `opencv-contrib-python` depending on the release cycle.
  - **Recommended path on Windows ARM64**: Install **Python 3.12 (64-bit x64)** from python.org, which runs seamlessly under Windows 11 Prism x64 emulation with full wheel compatibility for `mediapipe` and `opencv-contrib-python`.
  - If using native ARM64 Python, install `numpy`, `scipy`, `pandas`, and `scikit-learn` via `conda-forge` or prebuilt ARM64 wheels, and verify `mediapipe` availability before running.

---

## Privacy, Consent & Local Storage Policy

This system is designed with **privacy-by-design** defaults:

1. **Consent First**: Both `enroll_student.py` and `main.py` enforce explicit consent confirmation (interactive prompt or `--consent` flag after documented consent is collected), and the Streamlit dashboard disables capture until the consent checkbox is checked.
2. **100% Local Processing & Storage**: Raw video frames are processed in memory and are **never** uploaded to external servers or cloud APIs. Enrolled face crops (`data/students/`), LBPH models (`models/lbph_face_recognizer.yml`), and CSV attendance/behavior reports (`outputs/reports/`) remain strictly on local disk.
3. **Privacy Mode**: Pass `--blur-unrecognized` in `main.py` (or toggle *"Blur unrecognized faces"* in Streamlit) to automatically Gaussian-blur non-enrolled individuals on rendered frames.
4. **Data Retention**: Delete `data/students/<student_id>_<name>/` and rerun `python enroll_student.py --retrain-only` at any time to purge a student's biometric template.

---

## Step-by-Step Run Instructions

### Step 1: Download Pre-trained Vision Models

Downloads `face_detection_yunet_2023mar.onnx` and `face_landmarker.task` into `models/`:

```powershell
python download_models.py
```

*(If offline, the pipeline automatically falls back to OpenCV Haar Cascade and MediaPipe FaceMesh.)*

### Step 2: Generate Sample Data & Train the Attention Random Forest Classifier

Generates `data/sample_training_data.csv`, runs 5-fold cross-validation + classification report, and saves `models/attention_rf.pkl`:

```powershell
python train_classifier.py
```

### Step 3: Enroll Students (Optional for Named Attendance)

Enroll via webcam (`--source 0`), video file, or an image directory:

```powershell
# From webcam (captures 25 crops and trains LBPH)
python enroll_student.py --student-id S001 --name "Aarav Sharma" --source 0 --consent

# Or from an existing folder of face photos
python enroll_student.py --student-id S002 --name "Priya Nair" --images .\photos\priya --consent
```

### Step 4: Run the Analysis Pipeline (CLI)

```powershell
# Webcam at 5 FPS
python main.py --source 0 --fps 5 --window-seconds 5 --consent

# Recorded lecture video (headless with CSV reports + annotated video export)
python main.py --source .\lecture.mp4 --fps 5 --no-display --save-video .\outputs\annotated.mp4 --consent

# RTSP classroom camera
python main.py --source "rtsp://username:password@192.168.1.50:554/stream1" --fps 5 --consent
```

Reports are written to `outputs/reports/`:
- `attendance_<session_id>.csv`
- `behavior_summary_<session_id>.csv`
- `behavior_timeline_<session_id>.csv`

### Step 5: Launch the Streamlit Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

### Step 6: Run Unit & Integration Tests

```powershell
python -m pytest -v
```
