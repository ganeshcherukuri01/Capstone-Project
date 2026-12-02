"""End-to-end integration test running a synthetic video file through the full pipeline."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from config import DEFAULT_CONFIG
from modules.frame_extractor import FrameExtractor
from modules.pipeline import ClassroomAnalysisPipeline
from modules.reporting import ClassroomReporter
from modules.video_acquisition import VideoAcquisition


def test_end_to_end_synthetic_video_pipeline(tmp_path) -> None:
    video_path = tmp_path / "synthetic_classroom.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 360),
    )
    assert writer.isOpened()

    for idx in range(20):
        frame = np.full((360, 640, 3), 180, dtype=np.uint8)
        cv2.circle(frame, (320, 180), 60, (210, 180, 160), -1)
        cv2.circle(frame, (295, 165), 8, (30, 30, 30), -1)
        cv2.circle(frame, (345, 165), 8, (30, 30, 30), -1)
        cv2.putText(
            frame,
            f"f={idx}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (10, 10, 10),
            2,
        )
        writer.write(frame)
    writer.release()

    cfg = replace(
        DEFAULT_CONFIG,
        paths=replace(
            DEFAULT_CONFIG.paths,
            reports_dir=tmp_path / "reports",
            live_state_path=tmp_path / "live_state.json",
            lbph_model_path=tmp_path / "missing_lbph.yml",
            student_labels_path=tmp_path / "missing_labels.json",
            attention_rf_path=tmp_path / "missing_rf.pkl",
        ),
        video=replace(DEFAULT_CONFIG.video, target_fps=5.0),
        classifier=replace(DEFAULT_CONFIG.classifier, window_seconds=1.0),
    )

    pipeline = ClassroomAnalysisPipeline(config=cfg)
    try:
        with VideoAcquisition(source=video_path, config=cfg.video) as acq:
            extractor = FrameExtractor(
                target_fps=cfg.video.target_fps,
                source_fps=acq.metadata.fps,
                is_live=acq.metadata.is_live,
            )
            sampled_frames = list(extractor.extract(acq))
            assert len(sampled_frames) == 10

            for sampled in sampled_frames:
                out = pipeline.process_frame(
                    sampled.frame,
                    timestamp_sec=sampled.timestamp_sec,
                    frame_index=sampled.sampled_index,
                )
                assert out.annotated_frame.shape[2] == 3

        pipeline.finalize_session(end_timestamp_sec=sampled_frames[-1].timestamp_sec)
        live_json = pipeline.export_live_state()
        assert live_json.exists()

        reporter = ClassroomReporter(reports_dir=cfg.paths.reports_dir)
        att_csv, beh_csv, time_csv = reporter.export_session_reports(
            student_states=pipeline.student_states.values(),
            windows=pipeline.window_history,
            session_id=pipeline.session_id,
        )
        assert att_csv.exists()
        assert beh_csv.exists()
        assert time_csv.exists()
    finally:
        pipeline.close()
