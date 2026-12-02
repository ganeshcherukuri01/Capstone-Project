"""Streamlit dashboard — 3 tabs: Analysis | Student Registration | Reports."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG, setup_logging
from dashboard.registration import (
    delete_student,
    list_enrolled_students,
    retrain_lbph,
    save_face_sample,
)
from modules.frame_extractor import FrameExtractor
from modules.pipeline import ClassroomAnalysisPipeline
from modules.reporting import ClassroomReporter
from modules.video_acquisition import VideoAcquisition

setup_logging(DEFAULT_CONFIG.log_level, DEFAULT_CONFIG.paths.log_file_path)
DEFAULT_CONFIG.paths.ensure_directories()

st.set_page_config(
    page_title="AI Classroom Attention & Behavior Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

STATE_EMOJI = {"engaged": "🟢", "distracted": "🟠", "drowsy": "🔴", "idle": "🔵"}
EMOTION_EMOJI = {"happy": "😄", "neutral": "😐", "sad": "😢", "focused": "🎯"}

# ─────────────────────────────────────────────────────────────────────────────
# HTML helpers (pyarrow-free)
# ─────────────────────────────────────────────────────────────────────────────

def _html_table(rows: List[Dict[str, Any]], cols: List[tuple]) -> str:
    """Render an arbitrary list-of-dicts as a styled HTML table."""
    if not rows:
        return "<p><em>No data.</em></p>"
    hdr = "".join(f"<th>{label}</th>" for _, label in cols)
    body = ""
    for r in rows:
        cells = "".join(f"<td>{r.get(key, '')}</td>" for key, _ in cols)
        body += f"<tr>{cells}</tr>"
    return (
        "<style>.cvt{border-collapse:collapse;width:100%;font-size:.82rem}"
        ".cvt th{background:#1f4068;color:#fff;padding:5px 10px;text-align:left}"
        ".cvt td{padding:4px 10px;border-bottom:1px solid #2d2d2d}"
        ".cvt tr:hover td{background:#1a1a2e}</style>"
        f"<table class='cvt'><thead><tr>{hdr}</tr></thead><tbody>{body}</tbody></table>"
    )


def _student_status_html(students_rows: List[Dict[str, Any]]) -> str:
    cols = [
        ("student_id", "ID"), ("name", "Name"), ("attendance", "Attendance"),
        ("current_attention_state", "Attention"), ("using_mobile", "Mobile"),
        ("current_emotion", "Emotion"), ("emotion_engagement_score", "Engagement"),
        ("ear", "EAR"), ("yaw_deg", "Yaw°"), ("blink_count", "Blinks"),
        ("total_seen_seconds", "Seen(s)"),
    ]
    rows = []
    for r in students_rows:
        d = dict(r)
        state = str(d.get("current_attention_state", "idle"))
        d["current_attention_state"] = f"{STATE_EMOJI.get(state, '⚪')} {state}"
        att = d.get("attendance", "absent")
        d["attendance"] = "✅ Present" if att == "present" else "❌ Absent"
        d["using_mobile"] = "📱 Yes" if d.get("using_mobile") else "—"
        emo = str(d.get("current_emotion", ""))
        d["current_emotion"] = f"{EMOTION_EMOJI.get(emo, '')} {emo}"
        for k in ("emotion_engagement_score", "ear", "yaw_deg", "total_seen_seconds"):
            if isinstance(d.get(k), float):
                d[k] = f"{d[k]:.2f}"
        rows.append(d)
    return _html_table(rows, cols)


# ─────────────────────────────────────────────────────────────────────────────
# Charts (plotly — no pyarrow)
# ─────────────────────────────────────────────────────────────────────────────

def _build_timeline(windows_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not windows_rows:
        return pd.DataFrame()
    buckets: Dict[int, List] = defaultdict(list)
    for w in windows_rows:
        buckets[w.get("window_index", 0)].append(w)
    rows = []
    for idx in sorted(buckets):
        grp = buckets[idx]
        total = len(grp)
        cnt = Counter(w.get("attention_state", "idle") for w in grp)
        rows.append({
            "window_end_sec": max(w.get("window_end_sec", 0.0) for w in grp),
            "engaged_pct":    round(100.0 * cnt.get("engaged", 0) / total, 1),
            "distracted_pct": round(100.0 * cnt.get("distracted", 0) / total, 1),
            "drowsy_pct":     round(100.0 * cnt.get("drowsy", 0) / total, 1),
            "idle_pct":       round(100.0 * cnt.get("idle", 0) / total, 1),
        })
    return pd.DataFrame(rows)


def _plot_line(timeline_df: pd.DataFrame, key: str) -> None:
    if timeline_df.empty:
        st.caption("Trends appear after the first time-window closes.")
        return
    fig = px.line(
        timeline_df, x="window_end_sec",
        y=["engaged_pct", "distracted_pct", "drowsy_pct", "idle_pct"],
        labels={"value": "Class %", "window_end_sec": "Time (s)", "variable": "State"},
        title="Attention Over Time",
        color_discrete_map={"engaged_pct": "#3ddc84", "distracted_pct": "#ff8c00",
                             "drowsy_pct": "#ef4444", "idle_pct": "#6c97d4"},
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


def _plot_bar(windows_rows: List[Dict[str, Any]], key: str) -> None:
    if not windows_rows:
        st.caption("Waiting for completed time windows.")
        return
    cnt = Counter(w.get("attention_state", "idle") for w in windows_rows)
    fig = px.bar(
        x=list(cnt.keys()), y=list(cnt.values()),
        labels={"x": "State", "y": "Windows"}, title="Window Counts by State",
        color=list(cnt.keys()),
        color_discrete_map={"engaged": "#3ddc84", "distracted": "#ff8c00",
                             "drowsy": "#ef4444", "idle": "#6c97d4"},
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


# ─────────────────────────────────────────────────────────────────────────────
# Shared analytics panel
# ─────────────────────────────────────────────────────────────────────────────

def render_analytics(
    students_rows: List[Dict[str, Any]],
    windows_rows: List[Dict[str, Any]],
    alerts_rows: List[Dict[str, Any]],
    session_id: str,
    key: str = "panel",
) -> None:
    present = sum(1 for s in students_rows if s.get("attendance") == "present")
    mean_eng = (sum(s.get("emotion_engagement_score", 0.0) for s in students_rows)
                / max(1, len(students_rows)))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("👥 Tracked", len(students_rows))
    c2.metric("✅ Present", present)
    c3.metric("📊 Engagement", f"{mean_eng:.2f}")
    c4.metric("🪟 Windows", len(windows_rows))
    c5.metric("🚨 Alerts", len(alerts_rows))

    st.subheader("📋 Per-Student Status")
    st.markdown(_student_status_html(students_rows), unsafe_allow_html=True)

    col_l, col_r = st.columns(2)
    tl = _build_timeline(windows_rows)
    with col_l:
        st.subheader("📈 Attention Trends")
        _plot_line(tl, key=f"{key}_line")
    with col_r:
        st.subheader("📊 State Breakdown")
        _plot_bar(windows_rows, key=f"{key}_bar")

    st.subheader("🚨 Alerts")
    if not alerts_rows:
        st.success("No alerts.")
    else:
        for a in reversed(alerts_rows[-8:]):
            msg = f"[{a.get('alert_type','').upper()}] {a.get('message','')}"
            (st.error if a.get("severity") == "high" else st.warning)(msg)

    st.subheader("⬇️ Export")
    e1, e2 = st.columns(2)
    if students_rows:
        e1.download_button("Attendance CSV",
                           pd.DataFrame(students_rows).to_csv(index=False).encode(),
                           file_name=f"attendance_{session_id}.csv", mime="text/csv",
                           key=f"{key}_att")
    if windows_rows:
        e2.download_button("Behavior CSV",
                           pd.DataFrame(windows_rows).to_csv(index=False).encode(),
                           file_name=f"behavior_{session_id}.csv", mime="text/csv",
                           key=f"{key}_beh")


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

def _init() -> None:
    defaults: Dict[str, Any] = {
        "running": False, "stop_requested": False,
        "last_frame_jpg": None,
        "students_rows": [], "windows_rows": [], "alerts_rows": [],
        "session_id": "", "exported_paths": None,
        # registration
        "reg_captures": [],        # list of raw JPEG bytes captured so far
        "reg_sample_count": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


# ─────────────────────────────────────────────────────────────────────────────
# Live analysis runner
# ─────────────────────────────────────────────────────────────────────────────

def run_live_session(
    source: Any, target_fps: float, window_sec: float,
    max_frames: Optional[int], blur: bool,
) -> None:
    cfg = replace(
        DEFAULT_CONFIG,
        video=replace(DEFAULT_CONFIG.video, target_fps=float(target_fps)),
        classifier=replace(DEFAULT_CONFIG.classifier, window_seconds=float(window_sec)),
        privacy=replace(DEFAULT_CONFIG.privacy, blur_unrecognized_faces=blur),
    )
    pipeline = ClassroomAnalysisPipeline(config=cfg)
    reporter = ClassroomReporter(reports_dir=cfg.paths.reports_dir)
    st.session_state.session_id = pipeline.session_id

    v_ph = st.empty()
    kpi_ph = st.empty()
    tbl_ph = st.empty()
    alt_ph = st.empty()
    last_ts = 0.0
    last_ui = 0.0

    try:
        with VideoAcquisition(source=source, config=cfg.video) as acq:
            meta = acq.metadata
            ext = FrameExtractor(target_fps=cfg.video.target_fps,
                                 source_fps=meta.fps, is_live=meta.is_live)
            for sampled in ext.extract(acq, max_frames=max_frames):
                if st.session_state.stop_requested:
                    break
                t0 = time.perf_counter()
                last_ts = sampled.timestamp_sec
                out = pipeline.process_frame(sampled.frame, sampled.timestamp_sec,
                                             sampled.sampled_index)
                proc_ms = (time.perf_counter() - t0) * 1000.0

                ok, jpg = cv2.imencode(".jpg", out.annotated_frame,
                                       [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    st.session_state.last_frame_jpg = jpg.tobytes()
                    v_ph.image(st.session_state.last_frame_jpg,
                               caption=(f"Session {pipeline.session_id} | "
                                        f"t={last_ts:.1f}s | {proc_ms:.0f} ms/frame"),
                               width=760)

                st.session_state.students_rows = [
                    {k: v for k, v in asdict(s).items() if k != "engagement_history"}
                    for s in pipeline.student_states.values()]
                st.session_state.windows_rows  = [asdict(w) for w in pipeline.window_history]
                st.session_state.alerts_rows   = [asdict(a) for a in pipeline.alerts]

                now = time.monotonic()
                if out.emitted_windows or (now - last_ui) >= 1.5:
                    last_ui = now
                    pipeline.export_live_state()
                    present = sum(1 for s in st.session_state.students_rows
                                  if s.get("attendance") == "present")
                    mean_eng = (sum(s.get("emotion_engagement_score", 0.0)
                                    for s in st.session_state.students_rows)
                                / max(1, len(st.session_state.students_rows)))
                    with kpi_ph.container():
                        c1,c2,c3,c4 = st.columns(4)
                        c1.metric("👥 Tracked", len(st.session_state.students_rows))
                        c2.metric("✅ Present", present)
                        c3.metric("📊 Engagement", f"{mean_eng:.2f}")
                        c4.metric("🚨 Alerts", len(st.session_state.alerts_rows))
                    with tbl_ph.container():
                        st.markdown(_student_status_html(st.session_state.students_rows),
                                    unsafe_allow_html=True)
                    with alt_ph.container():
                        if st.session_state.alerts_rows:
                            a = st.session_state.alerts_rows[-1]
                            fn = st.error if a.get("severity")=="high" else st.warning
                            fn(f"[{a.get('alert_type','').upper()}] {a.get('message','')}")

    except Exception as exc:
        import traceback
        st.error(f"Error: {exc}")
        st.code(traceback.format_exc())
    finally:
        pipeline.finalize_session(end_timestamp_sec=last_ts)
        pipeline.export_live_state()
        paths = reporter.export_session_reports(
            student_states=pipeline.student_states.values(),
            windows=pipeline.window_history,
            session_id=pipeline.session_id,
        )
        st.session_state.students_rows = [
            {k: v for k, v in asdict(s).items() if k != "engagement_history"}
            for s in pipeline.student_states.values()]
        st.session_state.windows_rows  = [asdict(w) for w in pipeline.window_history]
        st.session_state.alerts_rows   = [asdict(a) for a in pipeline.alerts]
        st.session_state.exported_paths = [str(p) for p in paths]
        st.session_state.running = False
        st.session_state.stop_requested = False
        pipeline.close()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: Student Registration
# ─────────────────────────────────────────────────────────────────────────────

def render_registration_tab() -> None:
    st.header("👤 Student Registration / Enrollment")
    st.caption(
        "Register a new student by filling in their details and capturing 20–30 "
        "face photos. The LBPH recognition model is retrained automatically after enrollment."
    )

    # ── 1. Student details form ──────────────────────────────────────
    with st.form("reg_form", clear_on_submit=False):
        st.subheader("1️⃣  Student Details")
        col1, col2 = st.columns(2)
        student_id = col1.text_input("Student ID *", placeholder="e.g. S001")
        name       = col2.text_input("Full Name *",  placeholder="e.g. Aarav Sharma")
        col3, col4, col5 = st.columns([2, 1, 1])
        course     = col3.text_input("Course Name",  placeholder="e.g. Machine Learning / Data Structures")
        department = col4.text_input("Department",   placeholder="e.g. CSE")
        year       = col5.selectbox("Year", ["1st Year", "2nd Year", "3rd Year", "4th Year"])
        submitted  = st.form_submit_button("Save Details & Proceed to Capture →", type="primary")

    if submitted:
        if not student_id.strip() or not name.strip():
            st.error("Student ID and Full Name are required.")
            return
        dept_clean = department.strip()
        dept_year = f"{dept_clean}/{year}" if dept_clean else year
        st.session_state["reg_student_id"]   = student_id.strip()
        st.session_state["reg_name"]         = name.strip()
        st.session_state["reg_course"]       = course.strip()
        st.session_state["reg_dept_year"]    = dept_year
        st.session_state["reg_captures"]     = []
        st.session_state["reg_sample_count"] = 0
        st.success(f"Details saved for **{name.strip()}** ({student_id.strip()}). "
                   "Proceed to capture below.")

    if "reg_student_id" not in st.session_state:
        st.info("👆 Fill in student details above to begin.")
        _render_enrolled_table()
        return

    sid       = st.session_state["reg_student_id"]
    sname     = st.session_state["reg_name"]
    course    = st.session_state["reg_course"]
    dept_year = st.session_state["reg_dept_year"]
    target_samples = 25

    st.markdown("---")
    st.subheader("2️⃣  Capture Face Samples")
    st.info(
        f"Registering: **{sname}** (ID: `{sid}`, Course: `{course or '-'}`, "
        f"Dept/Year: `{dept_year}`)  \n"
        f"Captured so far: **{st.session_state['reg_sample_count']} / {target_samples}**"
    )
    st.progress(min(st.session_state["reg_sample_count"] / target_samples, 1.0))

    capture_method = st.radio(
        "Capture method",
        ["📷 Webcam (live)", "🗂️ Upload photos"],
        horizontal=True,
    )

    if capture_method == "📷 Webcam (live)":
        st.caption(
            "👉 Look at the camera, change your angle/expression slightly between shots. "
            "Click **Take Photo** for each capture."
        )
        cam_img = st.camera_input("Take a face photo")
        if cam_img is not None:
            # Decode JPEG bytes from st.camera_input
            jpg_bytes = cam_img.getvalue()
            nparr = np.frombuffer(jpg_bytes, np.uint8)
            bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if bgr is not None:
                idx = st.session_state["reg_sample_count"] + 1
                ok, msg = save_face_sample(sid, sname, course, dept_year, bgr, idx)
                if ok:
                    st.session_state["reg_sample_count"] += 1
                    st.session_state["reg_captures"].append(jpg_bytes)
                st.success(f"Sample {idx}: {msg}") if ok else st.warning(msg)

        # Show last 5 thumbnails
        if st.session_state["reg_captures"]:
            st.caption("Recent captures:")
            thumb_cols = st.columns(min(5, len(st.session_state["reg_captures"])))
            for i, jpg in enumerate(st.session_state["reg_captures"][-5:]):
                thumb_cols[i].image(jpg, width=100)

    else:  # Upload photos
        st.caption("Upload 20–30 clear face photos (JPG/PNG). Different angles are ideal.")
        uploaded_files = st.file_uploader(
            "Select face photos",
            type=["jpg", "jpeg", "png", "bmp"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            with st.spinner(f"Processing {len(uploaded_files)} image(s)…"):
                start_idx = st.session_state["reg_sample_count"] + 1
                success_count = 0
                msgs = []
                for i, f in enumerate(uploaded_files, start=start_idx):
                    nparr = np.frombuffer(f.read(), np.uint8)
                    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        msgs.append(f"⚠️ Could not read {f.name}")
                        continue
                    ok, msg = save_face_sample(sid, sname, course, dept_year, bgr, i)
                    if ok:
                        success_count += 1
                        st.session_state["reg_sample_count"] += 1
                    msgs.append(f"{'✅' if ok else '❌'} {f.name}: {msg}")
            for m in msgs:
                st.write(m)

    # ── 3. Finish & train ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("3️⃣  Finish & Train Model")
    n = st.session_state["reg_sample_count"]

    if n < 5:
        st.warning(f"Need at least 5 samples to train (you have {n}). Keep capturing.")
    else:
        if n < target_samples:
            st.warning(f"You have {n} samples (recommended: {target_samples}). "
                       "More samples → better accuracy, but you can train now.")

        col_train, col_reset = st.columns([2, 1])
        if col_train.button("🧠 Train LBPH Recognition Model", type="primary"):
            with st.spinner("Training LBPH face recognizer on all enrolled students…"):
                ok, msg = retrain_lbph()
            (st.success if ok else st.error)(msg)
            if ok:
                st.balloons()
                # Clear registration state so a new student can be registered
                for k in ("reg_student_id","reg_name","reg_course","reg_dept_year",
                          "reg_captures","reg_sample_count"):
                    st.session_state.pop(k, None)

        if col_reset.button("🔄 Register Another Student"):
            for k in ("reg_student_id","reg_name","reg_course","reg_dept_year",
                      "reg_captures","reg_sample_count"):
                st.session_state.pop(k, None)
            st.rerun()

    # ── 4. Enrolled students table ───────────────────────────────────
    st.markdown("---")
    _render_enrolled_table()


def _render_enrolled_table() -> None:
    st.subheader("📋 Enrolled Students")
    enrolled = list_enrolled_students()
    if not enrolled:
        st.info("No students enrolled yet. Register your first student above.")
        return

    cols = [
        ("student_id", "ID"), ("name", "Name"), ("course", "Course Name"),
        ("department_year", "Department / Year"), ("face_samples", "Samples"),
    ]
    st.markdown(_html_table(enrolled, cols), unsafe_allow_html=True)
    st.caption(f"Total enrolled: **{len(enrolled)}** student(s)")

    # Delete student
    with st.expander("🗑️ Remove a student from enrollment"):
        folder_opts = {f"{e['name']} ({e['student_id']})": e["folder"] for e in enrolled}
        chosen = st.selectbox("Select student to delete", list(folder_opts.keys()))
        if st.button("Delete & Retrain", type="secondary"):
            ok, msg = delete_student(folder_opts[chosen])
            (st.success if ok else st.error)(msg)
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: Monitor & Reports
# ─────────────────────────────────────────────────────────────────────────────

def render_monitor_tab() -> None:
    st.header("📡 Monitor CLI Session & Reports")
    col_r, col_a = st.columns([1, 3])
    if col_r.button("🔄 Refresh"):
        st.rerun()
    auto = col_a.checkbox("Auto-refresh every 3 s")

    live_path = DEFAULT_CONFIG.paths.live_state_path
    if live_path.exists():
        payload = json.loads(live_path.read_text(encoding="utf-8"))
        st.caption(f"Session `{payload.get('session_id')}` | "
                   f"Updated `{payload.get('updated_at_utc')}`")
        render_analytics(
            payload.get("students", []),
            payload.get("windows", []),
            payload.get("alerts", []),
            str(payload.get("session_id", "live")),
            key="monitor",
        )
    else:
        st.info("No live session found. Run `python main.py --source 0 --consent` "
                "in a terminal, or start analysis in the first tab.")

    st.divider()
    st.subheader("📁 Saved Reports")
    files = sorted(DEFAULT_CONFIG.paths.reports_dir.glob("*.csv"), reverse=True)
    if not files:
        st.caption("No saved reports yet.")
    else:
        sel = st.selectbox("Select a report", files, format_func=lambda p: p.name)
        if sel:
            rows_csv = pd.read_csv(sel).to_dict(orient="records")
            if rows_csv:
                col_keys = [(k, k) for k in rows_csv[0].keys()]
                st.markdown(_html_table(rows_csv[:200], col_keys), unsafe_allow_html=True)
            st.download_button(f"⬇️ Download {sel.name}", data=sel.read_bytes(),
                               file_name=sel.name, mime="text/csv")

    if auto:
        time.sleep(3.0)
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _init()

    st.title("🎓 AI Classroom Attention & Behavior Analysis")
    st.caption(
        "Local-only • YuNet detection • MediaPipe landmarks • "
        "LBPH recognition • Random Forest attention classification"
    )

    tab_analysis, tab_register, tab_monitor = st.tabs([
        "▶️  Live Analysis",
        "👤  Student Registration",
        "📡  Monitor & Reports",
    ])

    # Default pipeline parameters (configured in config.py)
    target_fps = DEFAULT_CONFIG.video.target_fps
    window_sec = DEFAULT_CONFIG.classifier.window_seconds
    max_frames: Optional[int] = None
    blur_unk   = DEFAULT_CONFIG.privacy.blur_unrecognized_faces

    # ── Tab 1: Live Analysis ─────────────────────────────────────────
    with tab_analysis:
        source_kind = st.selectbox(
            "Video Source",
            ["📂 Upload Video File", "🎥 Webcam", "📡 RTSP Stream"],
        )
        resolved_source: Optional[Any] = None
        if "Webcam" in source_kind:
            cam_idx = st.number_input("Webcam Index", 0, step=1)
            resolved_source = int(cam_idx)
        elif "RTSP" in source_kind:
            rtsp = st.text_input("RTSP URL", placeholder="rtsp://user:pass@ip:554/stream1")
            resolved_source = rtsp.strip() or None
        else:
            uploaded = st.file_uploader("Upload classroom video",
                                        type=["mp4", "avi", "mov", "mkv"])
            if uploaded is not None:
                sp = DEFAULT_CONFIG.paths.uploads_dir / uploaded.name
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_bytes(uploaded.getbuffer())
                resolved_source = str(sp)
                st.caption(f"Saved to: `{sp}`")

        consent_ok = st.checkbox("✅ I confirm participant consent & local-only data policy")

        col_s, col_x = st.columns([1, 1])
        start_ok = col_s.button(
            "🚀 Start Analysis", type="primary",
            disabled=(not consent_ok or resolved_source is None),
        )
        if col_x.button("⏹️ Stop"):
            st.session_state.stop_requested = True

        if not consent_ok:
            st.info("Check the consent box above to enable analysis.")

        if start_ok and resolved_source is not None and consent_ok:
            st.session_state.running = True
            st.session_state.stop_requested = False
            run_live_session(resolved_source, target_fps, window_sec, max_frames, blur_unk)

        if st.session_state.last_frame_jpg is not None and not start_ok:
            st.image(st.session_state.last_frame_jpg,
                     caption="Last processed frame", width=760)

        if not start_ok and (st.session_state.students_rows or st.session_state.windows_rows):
            render_analytics(
                st.session_state.students_rows,
                st.session_state.windows_rows,
                st.session_state.alerts_rows,
                st.session_state.session_id,
                key="summary",
            )

        if st.session_state.exported_paths:
            st.success("✅ Session CSV reports saved:\n- " +
                       "\n- ".join(st.session_state.exported_paths))

    # ── Tab 2: Student Registration ──────────────────────────────────
    with tab_register:
        render_registration_tab()

    # ── Tab 3: Monitor & Reports ─────────────────────────────────────
    with tab_monitor:
        render_monitor_tab()


if __name__ == "__main__":
    main()
