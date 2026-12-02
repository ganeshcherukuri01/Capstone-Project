"""Student enrollment script: capture/import face samples and train LBPH recognizer."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Optional

import cv2

from config import DEFAULT_CONFIG, setup_logging
from modules.face_detector_tracker import FaceDetectorTracker
from modules.face_recognizer import FaceRecognizer
from modules.preprocessing import FramePreprocessor
from modules.video_acquisition import VideoAcquisition


logger = logging.getLogger("classroom_cv.enroll_student")


def sanitize_slug(value: str) -> str:
    """Convert student name or ID into a filesystem-safe token."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return cleaned.strip("_") or "student"


def verify_consent(consent_flag: bool) -> bool:
    """Ensure local biometric enrollment consent is acknowledged."""
    if consent_flag:
        return True
    print(
        "\n[PRIVACY NOTICE] Student face crops will be stored ONLY locally under "
        f"'{DEFAULT_CONFIG.paths.students_dir}'.\n"
        "Ensure documented student/guardian consent has been obtained before enrolling.\n"
    )
    reply = input("Confirm consent obtained and proceed? [y/N]: ").strip().lower()
    return reply in {"y", "yes"}


def enroll_from_video_source(
    student_id: str,
    name: str,
    source: str | int,
    num_samples: int,
    display: bool = True,
) -> Path:
    """Capture face crops from webcam or video file and save them locally."""
    paths = DEFAULT_CONFIG.paths
    paths.ensure_directories()

    folder_name = f"{sanitize_slug(student_id)}_{sanitize_slug(name)}"
    student_dir = paths.students_dir / folder_name
    student_dir.mkdir(parents=True, exist_ok=True)
    (student_dir / "meta.json").write_text(
        json.dumps({"student_id": student_id, "name": name}, indent=2),
        encoding="utf-8",
    )

    preprocessor = FramePreprocessor(DEFAULT_CONFIG.preprocess)
    detector = FaceDetectorTracker(
        config=DEFAULT_CONFIG.detection,
        yunet_model_path=paths.yunet_model_path,
    )
    recognizer = FaceRecognizer(
        config=DEFAULT_CONFIG.recognition,
        model_path=paths.lbph_model_path,
        labels_path=paths.student_labels_path,
    )

    saved = 0
    frame_idx = 0
    with VideoAcquisition(source=source, config=DEFAULT_CONFIG.video) as acq:
        logger.info(
            "Enrolling %s (%s) from %s. Target samples: %d",
            name,
            student_id,
            source,
            num_samples,
        )
        while saved < num_samples:
            ok, frame = acq.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            # Sample every 3rd frame to increase pose/expression diversity.
            if frame_idx % 3 != 0:
                continue

            prep = preprocessor.process(frame)
            detections = detector.detect(prep.enhanced_bgr, gray_frame=prep.gray_clahe)
            vis = prep.resized_bgr.copy()

            if detections:
                # Pick largest face in frame assuming one student enrolls at a time.
                primary = max(detections, key=lambda d: d.bbox[2] * d.bbox[3])
                crop = recognizer.prepare_face_crop(prep.gray_clahe, bbox=primary.bbox)
                sample_path = student_dir / f"sample_{saved + 1:03d}.png"
                cv2.imwrite(str(sample_path), crop)
                saved += 1

                x, y, w, h = primary.bbox
                cv2.rectangle(vis, (x, y), (x + w, y + h), (60, 210, 75), 2)
                cv2.putText(
                    vis,
                    f"Enrolling {name}: {saved}/{num_samples}",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (60, 210, 75),
                    2,
                )

            if display:
                cv2.imshow("Student Enrollment (Press Q to stop)", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break

    if display:
        cv2.destroyAllWindows()

    logger.info("Saved %d face sample(s) to %s", saved, student_dir)
    if saved == 0:
        raise RuntimeError("No face samples could be captured for enrollment.")
    return student_dir


def enroll_from_images_folder(
    student_id: str,
    name: str,
    images_dir: Path,
) -> Path:
    """Import face photos from a folder, detect faces, and store normalized crops."""
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    paths = DEFAULT_CONFIG.paths
    paths.ensure_directories()
    folder_name = f"{sanitize_slug(student_id)}_{sanitize_slug(name)}"
    student_dir = paths.students_dir / folder_name
    student_dir.mkdir(parents=True, exist_ok=True)
    (student_dir / "meta.json").write_text(
        json.dumps({"student_id": student_id, "name": name}, indent=2),
        encoding="utf-8",
    )

    preprocessor = FramePreprocessor(DEFAULT_CONFIG.preprocess)
    detector = FaceDetectorTracker(
        config=DEFAULT_CONFIG.detection,
        yunet_model_path=paths.yunet_model_path,
    )
    recognizer = FaceRecognizer(config=DEFAULT_CONFIG.recognition)

    saved = 0
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        prep = preprocessor.process(image)
        detections = detector.detect(prep.enhanced_bgr, gray_frame=prep.gray_clahe)
        bbox = (
            max(detections, key=lambda d: d.bbox[2] * d.bbox[3]).bbox
            if detections
            else None
        )
        crop = recognizer.prepare_face_crop(prep.gray_clahe, bbox=bbox)
        out_path = student_dir / f"sample_{saved + 1:03d}.png"
        cv2.imwrite(str(out_path), crop)
        saved += 1

    if saved == 0:
        raise RuntimeError(f"No valid images found in {images_dir}")

    logger.info("Imported %d face sample(s) into %s", saved, student_dir)
    return student_dir


def retrain_lbph_model() -> int:
    """Train and persist the LBPH face recognizer on all enrolled students."""
    paths = DEFAULT_CONFIG.paths
    recognizer = FaceRecognizer(
        config=DEFAULT_CONFIG.recognition,
        model_path=paths.lbph_model_path,
        labels_path=paths.student_labels_path,
    )
    total_samples = recognizer.train_from_directory(paths.students_dir)
    recognizer.save()
    logger.info(
        "LBPH model ready: %d total samples, %d student(s).",
        total_samples,
        len(recognizer.enrolled_students),
    )
    return total_samples


def main() -> int:
    """CLI entrypoint for student face enrollment and LBPH training."""
    parser = argparse.ArgumentParser(
        description="Enroll a student into the local LBPH face recognition database."
    )
    parser.add_argument("--student-id", help="Unique student identifier (e.g., S001).")
    parser.add_argument("--name", help="Student full name (e.g., 'Aarav Sharma').")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (0), RTSP URL, or video file path.",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=None,
        help="Optional directory of existing student photos instead of video capture.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_CONFIG.recognition.enroll_samples_count,
        help="Number of face samples to capture from video/webcam.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV preview window.",
    )
    parser.add_argument(
        "--retrain-only",
        action="store_true",
        help="Skip capture and retrain LBPH from existing folders in data/students/.",
    )
    parser.add_argument(
        "--consent",
        action="store_true",
        help="Acknowledge local biometric enrollment consent non-interactively.",
    )
    args = parser.parse_args()

    setup_logging(DEFAULT_CONFIG.log_level, DEFAULT_CONFIG.paths.log_file_path)

    if args.retrain_only:
        retrain_lbph_model()
        return 0

    if not args.student_id or not args.name:
        parser.error("--student-id and --name are required unless --retrain-only is set.")

    if DEFAULT_CONFIG.privacy.require_consent_ack and not verify_consent(args.consent):
        logger.warning("Enrollment aborted because consent was not confirmed.")
        return 1

    if args.images is not None:
        enroll_from_images_folder(args.student_id, args.name, args.images)
    else:
        source: str | int = int(args.source) if args.source.isdigit() else args.source
        enroll_from_video_source(
            student_id=args.student_id,
            name=args.name,
            source=source,
            num_samples=args.samples,
            display=not args.no_display,
        )

    retrain_lbph_model()
    return 0


if __name__ == "__main__":
    sys.exit(main())
