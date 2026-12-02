"""Student Registration helpers used by both the Streamlit dashboard and CLI."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import DEFAULT_CONFIG
from modules.face_detector_tracker import FaceDetectorTracker
from modules.face_recognizer import FaceRecognizer
from modules.preprocessing import FramePreprocessor


logger = logging.getLogger("classroom_cv.registration")


def sanitize_slug(value: str) -> str:
    """Convert a name / ID string into a filesystem-safe slug."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return cleaned.strip("_") or "student"


def student_folder(student_id: str, name: str) -> Path:
    """Return canonical student folder path (does NOT create it)."""
    return DEFAULT_CONFIG.paths.students_dir / f"{sanitize_slug(student_id)}_{sanitize_slug(name)}"


def list_enrolled_students() -> List[dict]:
    """Return a list of dicts describing every enrolled student folder."""
    students_dir = DEFAULT_CONFIG.paths.students_dir
    if not students_dir.exists():
        return []

    results = []
    for folder in sorted(students_dir.iterdir()):
        if not folder.is_dir():
            continue
        meta_file = folder / "meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        else:
            parts = folder.name.split("_", 1)
            meta = {
                "student_id": parts[0] if parts else folder.name,
                "name": parts[1].replace("_", " ") if len(parts) > 1 else folder.name,
                "course": "",
                "department_year": "",
            }
        image_count = len(
            [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )
        results.append(
            {
                "student_id": meta.get("student_id", ""),
                "name": meta.get("name", ""),
                "course": meta.get("course", ""),
                "department_year": meta.get("department_year", meta.get("class_name", "")),
                "face_samples": image_count,
                "folder": str(folder),
            }
        )
    return results


def save_face_sample(
    student_id: str,
    name: str,
    course: str,
    department_year: str,
    image_bgr: np.ndarray,
    sample_index: int,
) -> Tuple[bool, str]:
    """Detect face in image, crop, normalize and save one sample. Returns (ok, message)."""
    folder = student_folder(student_id, name)
    folder.mkdir(parents=True, exist_ok=True)

    meta_path = folder / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "student_id": student_id,
                "name": name,
                "course": course,
                "department_year": department_year,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    preprocessor = FramePreprocessor(DEFAULT_CONFIG.preprocess)
    detector = FaceDetectorTracker(
        config=DEFAULT_CONFIG.detection,
        yunet_model_path=DEFAULT_CONFIG.paths.yunet_model_path,
    )
    recognizer = FaceRecognizer(config=DEFAULT_CONFIG.recognition)

    try:
        prep = preprocessor.process(image_bgr)
        detections = detector.detect(prep.enhanced_bgr, gray_frame=prep.gray_clahe)
        bbox = (
            max(detections, key=lambda d: d.bbox[2] * d.bbox[3]).bbox
            if detections
            else None
        )
        crop = recognizer.prepare_face_crop(prep.gray_clahe, bbox=bbox)
        out_path = folder / f"sample_{sample_index:03d}.png"
        cv2.imwrite(str(out_path), crop)
        face_found = bbox is not None
        msg = "✅ Face detected and saved." if face_found else "⚠️ No face detected — saved full frame crop."
        return True, msg
    except Exception as exc:
        return False, f"❌ Error saving sample: {exc}"


def retrain_lbph() -> Tuple[bool, str]:
    """Retrain LBPH recognizer on all enrolled students. Returns (ok, message)."""
    recognizer = FaceRecognizer(
        config=DEFAULT_CONFIG.recognition,
        model_path=DEFAULT_CONFIG.paths.lbph_model_path,
        labels_path=DEFAULT_CONFIG.paths.student_labels_path,
    )
    try:
        total = recognizer.train_from_directory(DEFAULT_CONFIG.paths.students_dir)
        recognizer.save()
        n_students = len(recognizer.enrolled_students)
        return True, f"✅ LBPH model retrained on {total} samples from {n_students} student(s)."
    except Exception as exc:
        return False, f"❌ Retraining failed: {exc}"


def delete_student(folder_path: str) -> Tuple[bool, str]:
    """Remove a student's enrollment folder and retrain LBPH. Returns (ok, message)."""
    import shutil
    target = Path(folder_path)
    if not target.exists():
        return False, "Folder not found."
    try:
        shutil.rmtree(target)
        ok, msg = retrain_lbph()
        return ok, f"🗑️ Deleted {target.name}. {msg}"
    except Exception as exc:
        return False, f"❌ Delete failed: {exc}"
