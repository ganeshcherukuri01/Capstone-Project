"""Pipeline Stage 5A: LBPH face recognition for enrolled student identification."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import PathConfig, RecognitionConfig


logger = logging.getLogger("classroom_cv.face_recognizer")


@dataclass(frozen=True)
class StudentIdentity:
    """Enrolled student metadata."""

    numeric_label: int
    student_id: str
    name: str


@dataclass(frozen=True)
class RecognitionResult:
    """Output of LBPH face recognition for a single detected face."""

    student_id: str
    name: str
    distance: float
    similarity: float
    recognized: bool


class FaceRecognizer:
    """OpenCV LBPH face recognizer with local roster persistence."""

    def __init__(
        self,
        config: Optional[RecognitionConfig] = None,
        model_path: Optional[Path] = None,
        labels_path: Optional[Path] = None,
    ) -> None:
        self.config = config or RecognitionConfig()
        default_paths = PathConfig()
        self.model_path = model_path or default_paths.lbph_model_path
        self.labels_path = labels_path or default_paths.student_labels_path

        if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
            raise RuntimeError(
                "cv2.face.LBPHFaceRecognizer_create is unavailable. "
                "Install opencv-contrib-python."
            )

        self._recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=int(self.config.lbph_radius),
            neighbors=int(self.config.lbph_neighbors),
            grid_x=int(self.config.lbph_grid_x),
            grid_y=int(self.config.lbph_grid_y),
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._label_map: Dict[int, StudentIdentity] = {}
        self._is_trained: bool = False

    @property
    def is_trained(self) -> bool:
        """Return True if an LBPH model is trained or loaded."""
        return self._is_trained

    @property
    def enrolled_students(self) -> List[StudentIdentity]:
        """Return all enrolled student identities sorted by student_id."""
        return sorted(self._label_map.values(), key=lambda s: s.student_id)

    def prepare_face_crop(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Crop, grayscale, equalize, and resize a face region for LBPH."""
        if frame is None or frame.size == 0:
            raise ValueError("Cannot prepare face crop from empty image.")

        if bbox is not None:
            x, y, w, h = bbox
            img_h, img_w = frame.shape[:2]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid bounding box {bbox} for image {(img_w, img_h)}")
            crop = frame[y1:y2, x1:x2]
        else:
            crop = frame

        gray = (
            crop
            if crop.ndim == 2
            else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        )
        equalized = self._clahe.apply(gray)
        resized = cv2.resize(
            equalized,
            self.config.face_crop_size,
            interpolation=cv2.INTER_AREA,
        )
        return resized

    def train(
        self,
        face_images: Sequence[np.ndarray],
        labels: Sequence[int],
        label_map: Dict[int, StudentIdentity],
    ) -> None:
        """Train LBPH recognizer on preprocessed face crops and numeric labels."""
        if len(face_images) == 0:
            raise ValueError("Cannot train LBPH recognizer with zero samples.")
        if len(face_images) != len(labels):
            raise ValueError("face_images and labels must have equal length.")

        prepared = [self.prepare_face_crop(img) for img in face_images]
        label_arr = np.asarray(labels, dtype=np.int32)
        self._recognizer.train(prepared, label_arr)
        self._label_map = dict(label_map)
        self._is_trained = True
        logger.info(
            "Trained LBPH face recognizer on %d samples across %d student(s).",
            len(prepared),
            len(self._label_map),
        )

    def train_from_directory(self, students_dir: Path) -> int:
        """Load enrolled student face crops from disk and train LBPH model."""
        if not students_dir.exists():
            raise FileNotFoundError(f"Students directory does not exist: {students_dir}")

        face_images: List[np.ndarray] = []
        labels: List[int] = []
        label_map: Dict[int, StudentIdentity] = {}

        student_folders = sorted(
            [p for p in students_dir.iterdir() if p.is_dir()],
            key=lambda p: p.name,
        )

        for idx, folder in enumerate(student_folders, start=1):
            meta_file = folder / "meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                student_id = str(meta.get("student_id", folder.name))
                name = str(meta.get("name", folder.name))
            elif "_" in folder.name:
                student_id, name = folder.name.split("_", 1)
                name = name.replace("_", " ")
            else:
                student_id = folder.name
                name = folder.name

            image_paths = sorted(
                [
                    p
                    for p in folder.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                ]
            )
            if not image_paths:
                logger.warning("Skipping student folder '%s' with no images.", folder.name)
                continue

            label_map[idx] = StudentIdentity(
                numeric_label=idx,
                student_id=student_id,
                name=name,
            )
            for img_path in image_paths:
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    logger.warning("Failed to read enrollment image: %s", img_path)
                    continue
                face_images.append(img)
                labels.append(idx)
                # Augment with horizontal flip and lower-resolution classroom-distance view
                face_images.append(cv2.flip(img, 1))
                labels.append(idx)
                small = cv2.resize(img, (72, 72), interpolation=cv2.INTER_AREA)
                face_images.append(
                    cv2.resize(small, self.config.face_crop_size, interpolation=cv2.INTER_LINEAR)
                )
                labels.append(idx)

        if not face_images:
            raise RuntimeError(f"No valid student face images found under {students_dir}")

        self.train(face_images, labels, label_map)
        return len(face_images)

    def save(self) -> None:
        """Persist trained LBPH model and student label map to disk."""
        if not self._is_trained:
            raise RuntimeError("Cannot save an untrained LBPH model.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)

        self._recognizer.write(str(self.model_path))
        payload = {
            str(lbl): {
                "numeric_label": ident.numeric_label,
                "student_id": ident.student_id,
                "name": ident.name,
            }
            for lbl, ident in self._label_map.items()
        }
        self.labels_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved LBPH model to %s and labels to %s", self.model_path, self.labels_path)

    def load(self) -> bool:
        """Load persisted LBPH model and label map if present."""
        if not self.model_path.exists() or not self.labels_path.exists():
            logger.info("LBPH model or labels not found; running in anonymous track mode.")
            self._is_trained = False
            return False

        self._recognizer.read(str(self.model_path))
        raw = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self._label_map = {
            int(k): StudentIdentity(
                numeric_label=int(v["numeric_label"]),
                student_id=str(v["student_id"]),
                name=str(v["name"]),
            )
            for k, v in raw.items()
        }
        self._is_trained = True
        logger.info(
            "Loaded LBPH model with %d enrolled student(s).",
            len(self._label_map),
        )
        return True

    def predict(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        fallback_track_id: Optional[int] = None,
    ) -> RecognitionResult:
        """Recognize a face crop, returning Unknown (or Track-N) if below threshold."""
        unknown_id = (
            f"TRACK_{fallback_track_id:03d}"
            if fallback_track_id is not None
            else "UNKNOWN"
        )
        unknown_name = (
            f"Student #{fallback_track_id}"
            if fallback_track_id is not None
            else "Unknown"
        )

        if not self._is_trained or not self._label_map:
            return RecognitionResult(
                student_id=unknown_id,
                name=unknown_name,
                distance=999.0,
                similarity=0.0,
                recognized=False,
            )

        try:
            crop = self.prepare_face_crop(frame, bbox=bbox)
            label, distance = self._recognizer.predict(crop)
        except (ValueError, cv2.error) as exc:
            logger.debug("LBPH prediction skipped: %s", exc)
            return RecognitionResult(
                student_id=unknown_id,
                name=unknown_name,
                distance=999.0,
                similarity=0.0,
                recognized=False,
            )

        threshold = float(self.config.lbph_confidence_threshold)
        similarity = max(0.0, min(1.0, 1.0 - float(distance) / (threshold * 1.5)))
        identity = self._label_map.get(int(label))

        if identity is not None and float(distance) <= threshold:
            return RecognitionResult(
                student_id=identity.student_id,
                name=identity.name,
                distance=float(distance),
                similarity=similarity,
                recognized=True,
            )

        return RecognitionResult(
            student_id=unknown_id,
            name=unknown_name,
            distance=float(distance),
            similarity=similarity,
            recognized=False,
        )
