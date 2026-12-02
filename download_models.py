"""Download pre-trained YuNet face detector and MediaPipe Face Landmarker models."""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from config import DEFAULT_CONFIG, setup_logging


logger = logging.getLogger("classroom_cv.download_models")


@dataclass(frozen=True)
class ModelArtifact:
    """Download specification for a pre-trained vision model."""

    name: str
    url: str
    destination: Path
    min_bytes: int


def get_model_artifacts() -> Dict[str, ModelArtifact]:
    """Return registry of external model artifacts required by the pipeline."""
    paths = DEFAULT_CONFIG.paths
    return {
        "yunet": ModelArtifact(
            name="OpenCV YuNet Face Detector (2023mar)",
            url=(
                "https://github.com/opencv/opencv_zoo/raw/main/models/"
                "face_detection_yunet/face_detection_yunet_2023mar.onnx"
            ),
            destination=paths.yunet_model_path,
            min_bytes=100_000,
        ),
        "face_landmarker": ModelArtifact(
            name="MediaPipe Face Landmarker (float16)",
            url=(
                "https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            ),
            destination=paths.face_landmarker_path,
            min_bytes=1_000_000,
        ),
        "yolox": ModelArtifact(
            name="OpenCV Zoo YOLOX Object Detector (2022nov)",
            url=(
                "https://github.com/opencv/opencv_zoo/raw/main/models/"
                "object_detection_yolox/object_detection_yolox_2022nov.onnx"
            ),
            destination=paths.yolox_model_path,
            min_bytes=10_000_000,
        ),
    }


def download_file(artifact: ModelArtifact, force: bool = False) -> bool:
    """Download a single model artifact with size verification."""
    artifact.destination.parent.mkdir(parents=True, exist_ok=True)
    if (
        artifact.destination.exists()
        and not force
        and artifact.destination.stat().st_size >= artifact.min_bytes
    ):
        logger.info(
            "Model already exists (%s, %.2f MB): %s",
            artifact.name,
            artifact.destination.stat().st_size / (1024 * 1024),
            artifact.destination,
        )
        return True

    temp_path = artifact.destination.with_suffix(artifact.destination.suffix + ".part")
    logger.info("Downloading %s from %s ...", artifact.name, artifact.url)

    try:
        request = urllib.request.Request(
            artifact.url,
            headers={"User-Agent": "ClassroomAttentionCV/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as out:
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                out.write(chunk)

        size = temp_path.stat().st_size
        if size < artifact.min_bytes:
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded file for {artifact.name} is unexpectedly small ({size} bytes)."
            )

        temp_path.replace(artifact.destination)
        logger.info(
            "Downloaded %s (%.2f MB) -> %s",
            artifact.name,
            size / (1024 * 1024),
            artifact.destination,
        )
        return True
    except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
        temp_path.unlink(missing_ok=True)
        logger.error("Failed to download %s: %s", artifact.name, exc)
        return False


def main() -> int:
    """CLI entrypoint for downloading YuNet and MediaPipe models."""
    parser = argparse.ArgumentParser(
        description="Download YuNet and MediaPipe Face Landmarker models locally."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if they already exist locally.",
    )
    parser.add_argument(
        "--only",
        choices=("all", "yunet", "face_landmarker"),
        default="all",
        help="Download a specific model or all models.",
    )
    args = parser.parse_args()

    setup_logging(DEFAULT_CONFIG.log_level, DEFAULT_CONFIG.paths.log_file_path)
    DEFAULT_CONFIG.paths.ensure_directories()

    registry = get_model_artifacts()
    targets = (
        list(registry.values())
        if args.only == "all"
        else [registry[args.only]]
    )

    all_ok = True
    for artifact in targets:
        if not download_file(artifact, force=args.force):
            all_ok = False

    if not all_ok:
        logger.warning(
            "One or more downloads failed. The system can still run using Haar Cascade "
            "and MediaPipe FaceMesh fallbacks, or you can retry with network access."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
