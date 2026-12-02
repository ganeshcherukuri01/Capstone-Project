"""Unit tests for Stage 9: ClassroomReporter Pandas reports and CSV export."""

from __future__ import annotations

from modules.attention_classifier import WindowSummary
from modules.pipeline import StudentLiveStatus
from modules.reporting import ClassroomReporter


def test_reporting_dataframes_and_csv_export(tmp_path) -> None:
    reporter = ClassroomReporter(reports_dir=tmp_path)

    students = [
        StudentLiveStatus(
            student_id="S001",
            name="Alice",
            track_id=1,
            enrolled=True,
            attendance="present",
            first_seen_sec=0.0,
            last_seen_sec=10.0,
            total_seen_seconds=10.0,
            frames_seen=50,
            current_emotion="focused",
            emotion_engagement_score=0.92,
            current_attention_state="engaged",
            attention_confidence=0.88,
            ear=0.29,
            yaw_deg=3.0,
            pitch_deg=2.0,
            roll_deg=1.0,
            gaze_deviation=0.05,
            blink_count=2,
            engagement_history=[0.90, 0.94],
        ),
        StudentLiveStatus(
            student_id="S002",
            name="Bob",
            track_id=-1,
            enrolled=True,
            attendance="absent",
            first_seen_sec=None,
            last_seen_sec=None,
            total_seen_seconds=0.0,
            frames_seen=0,
            current_emotion="neutral",
            emotion_engagement_score=0.0,
            current_attention_state="idle",
            attention_confidence=0.0,
            ear=0.0,
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            gaze_deviation=0.0,
            blink_count=0,
        ),
    ]

    windows = [
        WindowSummary(
            window_index=0,
            window_start_sec=0.0,
            window_end_sec=5.0,
            timestamp_iso="2026-11-29T10:00:05+00:00",
            student_id="S001",
            student_name="Alice",
            track_id=1,
            sample_count=25,
            attention_state="engaged",
            attention_confidence=0.88,
            dominant_emotion="focused",
            mean_engagement_score=0.92,
            mean_ear=0.29,
            mean_abs_yaw=3.0,
            mean_abs_pitch=2.0,
            mean_gaze_deviation=0.05,
            state_probabilities={"engaged": 0.88, "distracted": 0.06, "drowsy": 0.02, "idle": 0.04},
        )
    ]

    att_path, beh_path, time_path = reporter.export_session_reports(
        student_states=students,
        windows=windows,
        session_id="test_session",
        session_date="2026-11-29",
    )

    assert att_path.exists()
    assert beh_path.exists()
    assert time_path.exists()

    att_df = reporter.build_attendance_dataframe(students, "test_session", "2026-11-29")
    assert len(att_df) == 2
    assert set(att_df["attendance_status"]) == {"present", "absent"}

    win_df = reporter.build_windows_dataframe(windows)
    beh_df = reporter.build_student_behavior_summary(win_df)
    assert beh_df.iloc[0]["engaged_pct"] == 100.0
