"""Pipeline Stage 9: Pandas-based attendance and attention/behavior trend reports."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import PathConfig
from modules.attention_classifier import WindowSummary
from modules.pipeline import StudentLiveStatus


logger = logging.getLogger("classroom_cv.reporting")


class ClassroomReporter:
    """Generate session/daily attendance reports and attention/behavior trend reports."""

    def __init__(self, reports_dir: Optional[Path] = None) -> None:
        self.reports_dir = reports_dir or PathConfig().reports_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_attendance_dataframe(
        student_states: Iterable[StudentLiveStatus],
        session_id: str,
        session_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Build a Pandas DataFrame summarizing per-student session/daily attendance."""
        report_date = session_date or date.today().isoformat()
        rows: List[Dict[str, object]] = []

        for s in student_states:
            mean_eng = (
                float(np.mean(s.engagement_history))
                if s.engagement_history
                else float(s.emotion_engagement_score)
            )
            rows.append(
                {
                    "date": report_date,
                    "session_id": session_id,
                    "student_id": s.student_id,
                    "student_name": s.name,
                    "enrolled": bool(s.enrolled),
                    "attendance_status": s.attendance,
                    "first_seen_sec": (
                        round(s.first_seen_sec, 2) if s.first_seen_sec is not None else None
                    ),
                    "last_seen_sec": (
                        round(s.last_seen_sec, 2) if s.last_seen_sec is not None else None
                    ),
                    "total_seen_seconds": round(float(s.total_seen_seconds), 2),
                    "frames_seen": int(s.frames_seen),
                    "mobile_frames_detected": int(s.mobile_frames_detected),
                    "mean_engagement_score": round(mean_eng, 3),
                    "latest_attention_state": s.current_attention_state,
                }
            )

        columns = [
            "date",
            "session_id",
            "student_id",
            "student_name",
            "enrolled",
            "attendance_status",
            "first_seen_sec",
            "last_seen_sec",
            "total_seen_seconds",
            "frames_seen",
            "mobile_frames_detected",
            "mean_engagement_score",
            "latest_attention_state",
        ]
        df = pd.DataFrame(rows, columns=columns)
        if not df.empty:
            df = df.sort_values(by=["attendance_status", "student_id"], ascending=[False, True])
            df = df.reset_index(drop=True)
        return df

    @staticmethod
    def build_windows_dataframe(windows: Iterable[WindowSummary]) -> pd.DataFrame:
        """Convert WindowSummary records into a flat Pandas DataFrame."""
        rows: List[Dict[str, object]] = []
        for w in windows:
            rows.append(
                {
                    "window_index": w.window_index,
                    "window_start_sec": round(w.window_start_sec, 2),
                    "window_end_sec": round(w.window_end_sec, 2),
                    "timestamp_iso": w.timestamp_iso,
                    "student_id": w.student_id,
                    "student_name": w.student_name,
                    "track_id": w.track_id,
                    "sample_count": w.sample_count,
                    "attention_state": w.attention_state,
                    "attention_confidence": round(w.attention_confidence, 3),
                    "dominant_emotion": w.dominant_emotion,
                    "mean_engagement_score": round(w.mean_engagement_score, 3),
                    "mean_ear": round(w.mean_ear, 3),
                    "mean_abs_yaw": round(w.mean_abs_yaw, 2),
                    "mean_abs_pitch": round(w.mean_abs_pitch, 2),
                    "mean_gaze_deviation": round(w.mean_gaze_deviation, 3),
                }
            )

        columns = [
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "timestamp_iso",
            "student_id",
            "student_name",
            "track_id",
            "sample_count",
            "attention_state",
            "attention_confidence",
            "dominant_emotion",
            "mean_engagement_score",
            "mean_ear",
            "mean_abs_yaw",
            "mean_abs_pitch",
            "mean_gaze_deviation",
        ]
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def build_student_behavior_summary(windows_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate per-student attention & behavior trends from window logs."""
        columns = [
            "student_id",
            "student_name",
            "total_windows",
            "engaged_pct",
            "distracted_pct",
            "drowsy_pct",
            "idle_pct",
            "mean_engagement_score",
            "dominant_emotion",
            "mean_ear",
            "mean_gaze_deviation",
        ]
        if windows_df.empty:
            return pd.DataFrame(columns=columns)

        rows: List[Dict[str, object]] = []
        for (student_id, student_name), grp in windows_df.groupby(
            ["student_id", "student_name"], sort=True
        ):
            total = len(grp)
            counts = grp["attention_state"].value_counts()
            dominant_emotion = grp["dominant_emotion"].mode().iloc[0]
            rows.append(
                {
                    "student_id": student_id,
                    "student_name": student_name,
                    "total_windows": int(total),
                    "engaged_pct": round(100.0 * counts.get("engaged", 0) / total, 1),
                    "distracted_pct": round(100.0 * counts.get("distracted", 0) / total, 1),
                    "drowsy_pct": round(100.0 * counts.get("drowsy", 0) / total, 1),
                    "idle_pct": round(100.0 * counts.get("idle", 0) / total, 1),
                    "mean_engagement_score": round(float(grp["mean_engagement_score"].mean()), 3),
                    "dominant_emotion": str(dominant_emotion),
                    "mean_ear": round(float(grp["mean_ear"].mean()), 3),
                    "mean_gaze_deviation": round(float(grp["mean_gaze_deviation"].mean()), 3),
                }
            )
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def build_class_trend_timeline(windows_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate class-wide attention & engagement trend per window index."""
        columns = [
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "active_students",
            "engaged_pct",
            "distracted_pct",
            "drowsy_pct",
            "idle_pct",
            "mean_engagement_score",
        ]
        if windows_df.empty:
            return pd.DataFrame(columns=columns)

        rows: List[Dict[str, object]] = []
        for win_idx, grp in windows_df.groupby("window_index", sort=True):
            total = len(grp)
            counts = grp["attention_state"].value_counts()
            rows.append(
                {
                    "window_index": int(win_idx),
                    "window_start_sec": float(grp["window_start_sec"].min()),
                    "window_end_sec": float(grp["window_end_sec"].max()),
                    "active_students": int(grp["student_id"].nunique()),
                    "engaged_pct": round(100.0 * counts.get("engaged", 0) / total, 1),
                    "distracted_pct": round(100.0 * counts.get("distracted", 0) / total, 1),
                    "drowsy_pct": round(100.0 * counts.get("drowsy", 0) / total, 1),
                    "idle_pct": round(100.0 * counts.get("idle", 0) / total, 1),
                    "mean_engagement_score": round(float(grp["mean_engagement_score"].mean()), 3),
                }
            )
        return pd.DataFrame(rows, columns=columns)

    def export_session_reports(
        self,
        student_states: Iterable[StudentLiveStatus],
        windows: Iterable[WindowSummary],
        session_id: str,
        session_date: Optional[str] = None,
    ) -> Tuple[Path, Path, Path]:
        """Generate and save attendance, student behavior summary, and class trend CSVs."""
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        attendance_df = self.build_attendance_dataframe(
            student_states=student_states,
            session_id=session_id,
            session_date=session_date,
        )
        windows_df = self.build_windows_dataframe(windows)
        behavior_df = self.build_student_behavior_summary(windows_df)
        timeline_df = self.build_class_trend_timeline(windows_df)

        attendance_path = self.reports_dir / f"attendance_{session_id}.csv"
        behavior_path = self.reports_dir / f"behavior_summary_{session_id}.csv"
        timeline_path = self.reports_dir / f"behavior_timeline_{session_id}.csv"

        attendance_df.to_csv(attendance_path, index=False, encoding="utf-8")
        behavior_df.to_csv(behavior_path, index=False, encoding="utf-8")
        timeline_df.to_csv(timeline_path, index=False, encoding="utf-8")

        logger.info(
            "Exported session reports: %s, %s, %s",
            attendance_path.name,
            behavior_path.name,
            timeline_path.name,
        )
        return attendance_path, behavior_path, timeline_path
