"""Main CLI entrypoint for the AI Classroom Attention & Behavior Analysis System."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2

from config import DEFAULT_CONFIG, SystemConfig, setup_logging
from modules.frame_extractor import FrameExtractor
from modules.pipeline import ClassroomAnalysisPipeline
from modules.reporting import ClassroomReporter
from modules.video_acquisition import VideoAcquisition


logger = logging.getLogger("classroom_cv.main")


def confirm_privacy_consent(consent_flag: bool) -> bool:
    """Verify user consent for local classroom video analysis."""
    if consent_flag:
        return True
    print(
        "\n[PRIVACY & CONSENT NOTICE]\n"
        "This system processes video locally and stores face recognition embeddings,\n"
        "attention logs, and attendance CSV reports strictly on this local machine.\n"
        "No frames or biometric data are transmitted externally.\n"
    )
    answer = input("Confirm participant consent has been obtained? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def run_analysis(
    source: str | int,
    config: SystemConfig,
    display: bool = True,
    max_frames: Optional[int] = None,
    save_video_path: Optional[Path] = None,
) -> None:
    """Run the full 9-stage classroom attention & behavior pipeline."""
    pipeline = ClassroomAnalysisPipeline(config=config)
    reporter = ClassroomReporter(reports_dir=config.paths.reports_dir)
    writer: Optional[cv2.VideoWriter] = None
    last_ts = 0.0

    try:
        with VideoAcquisition(source=source, config=config.video) as acq:
            meta = acq.metadata
            extractor = FrameExtractor(
                target_fps=config.video.target_fps,
                source_fps=meta.fps,
                is_live=meta.is_live,
            )

            for sampled in extractor.extract(acq, max_frames=max_frames):
                last_ts = sampled.timestamp_sec
                result = pipeline.process_frame(
                    sampled.frame,
                    timestamp_sec=sampled.timestamp_sec,
                    frame_index=sampled.sampled_index,
                )

                for alert in result.new_alerts:
                    logger.warning("[%s] %s", alert.alert_type.upper(), alert.message)

                if result.emitted_windows or sampled.sampled_index % 5 == 0:
                    pipeline.export_live_state()

                if save_video_path is not None:
                    if writer is None:
                        save_video_path.parent.mkdir(parents=True, exist_ok=True)
                        h, w = result.annotated_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            str(save_video_path),
                            fourcc,
                            max(1.0, config.video.target_fps),
                            (w, h),
                        )
                    writer.write(result.annotated_frame)

                if display:
                    cv2.imshow(
                        "AI Classroom Attention & Behavior Analysis (Press Q to quit)",
                        result.annotated_frame,
                    )
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        logger.info("User requested stop via 'Q'.")
                        break
    finally:
        pipeline.finalize_session(end_timestamp_sec=last_ts)
        pipeline.export_live_state()

        attendance_csv, behavior_csv, timeline_csv = reporter.export_session_reports(
            student_states=pipeline.student_states.values(),
            windows=pipeline.window_history,
            session_id=pipeline.session_id,
        )
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        pipeline.close()

        print("\n=== Session Summary ===")
        print(f"Session ID       : {pipeline.session_id}")
        print(f"Students Tracked : {len(pipeline.student_states)}")
        print(f"Windows Logged   : {len(pipeline.window_history)}")
        print(f"Alerts Triggered : {len(pipeline.alerts)}")
        print(f"Attendance CSV   : {attendance_csv}")
        print(f"Behavior CSV     : {behavior_csv}")
        print(f"Timeline CSV     : {timeline_csv}")


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="AI Classroom Attention & Behavior Analysis System"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (0), RTSP URL, or local video file path.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_CONFIG.video.target_fps,
        help="Target frame sampling FPS.",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_CONFIG.classifier.window_seconds,
        help="Aggregation window duration in seconds.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of sampled frames to process.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV window.",
    )
    parser.add_argument(
        "--save-video",
        type=Path,
        default=None,
        help="Optional output path to save annotated MP4 video.",
    )
    parser.add_argument(
        "--blur-unrecognized",
        action="store_true",
        help="Privacy option: blur unrecognized faces on annotated frames.",
    )
    parser.add_argument(
        "--consent",
        action="store_true",
        help="Acknowledge local consent notice non-interactively.",
    )
    args = parser.parse_args()

    setup_logging(DEFAULT_CONFIG.log_level, DEFAULT_CONFIG.paths.log_file_path)

    if DEFAULT_CONFIG.privacy.require_consent_ack and not confirm_privacy_consent(args.consent):
        logger.warning("Execution aborted: consent not confirmed.")
        return 1

    cfg = replace(
        DEFAULT_CONFIG,
        video=replace(DEFAULT_CONFIG.video, target_fps=float(args.fps)),
        classifier=replace(
            DEFAULT_CONFIG.classifier,
            window_seconds=float(args.window_seconds),
        ),
        privacy=replace(
            DEFAULT_CONFIG.privacy,
            blur_unrecognized_faces=bool(args.blur_unrecognized),
        ),
    )

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    run_analysis(
        source=source,
        config=cfg,
        display=not args.no_display,
        max_frames=args.max_frames,
        save_video_path=args.save_video,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
