"""Local Smart Parking & Illegal Parking Detection Streamlit App."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from parking_ai.detector import ParkingDetector
from parking_ai.sample_data import ensure_local_demo_assets
from parking_ai.violations import (
    ParkingMonitor,
    load_violations,
    save_violations,
    update_violation_status,
)
from parking_ai.zones import ParkingZone, default_demo_zones, load_zones, save_zones

DATA_DIR = Path("data")
ZONES_PATH = DATA_DIR / "zones.json"
REPORTS_PATH = DATA_DIR / "reports" / "violations.json"
EVIDENCE_DIR = DATA_DIR / "evidence"

st.set_page_config(
    page_title="Local Smart Parking AI",
    page_icon="🅿️",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root { --accent: #0f766e; }
    .stButton > button[kind="primary"] { background: var(--accent); border-color: var(--accent); }
    [data-testid="stMetricValue"] { color: var(--accent); }
    </style>
    """,
    unsafe_allow_html=True,
)

assets = ensure_local_demo_assets(DATA_DIR)
zones = load_zones(ZONES_PATH) if ZONES_PATH.exists() else default_demo_zones()

st.title("Local Smart Parking & Violation Monitor")
st.caption("100% local computer vision for open-slot detection, dwell-time violation alerts, privacy blurring, and human-in-the-loop authority reporting.")

with st.sidebar:
    st.header("Local Model & Rules")
    backend_label = st.selectbox(
        "Detector Backend",
        ["Synthetic Demo CV (Instant Offline)", "Ultralytics YOLO (yolo11n.pt / custom .pt)"],
        index=0,
        help="Use Synthetic Demo CV for the built-in top-down sample lot, or Ultralytics YOLO for real CCTV/camera footage.",
    )
    backend = "synthetic_cv" if backend_label.startswith("Synthetic") else "yolo"

    model_path = st.text_input("YOLO Weights Path", value="yolo11n.pt", disabled=(backend != "yolo"))
    conf_thresh = st.slider("Detection Confidence", 0.10, 0.90, 0.25, 0.05)
    dwell_sec = st.slider("Violation Dwell Threshold (sec)", 0.5, 30.0, 2.0, 0.5)
    privacy_blur = st.checkbox("Privacy Blur (Non-Offending Cars)", value=True)

    st.divider()
    if st.button("Reset Demo Violations"):
        save_violations([], REPORTS_PATH)
        st.success("Cleared local violation log.")

tab_monitor, tab_map, tab_review, tab_analytics = st.tabs(
    ["Live Monitor", "Driver Open-Spot Map", "Authority Review Queue", "Analytics & Zones"]
)


@st.cache_resource
def get_detector(selected_backend: str, weights: str, conf: float) -> ParkingDetector:
    return ParkingDetector(backend=selected_backend, model_path=weights, conf=conf)


with tab_monitor:
    col_ctrl, col_view = st.columns([1, 2], gap="large")
    with col_ctrl:
        source_mode = st.radio(
            "Input Source",
            ["Built-in Demo Video", "Built-in Demo Image", "Upload Local Image", "Upload Local Video"],
        )
        uploaded_file = None
        if source_mode == "Upload Local Image":
            uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        elif source_mode == "Upload Local Video":
            uploaded_file = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"])

        run_btn = st.button("Run Local Detection", type="primary", use_container_width=True)

    with col_view:
        frame_placeholder = st.empty()
        metrics_placeholder = st.empty()

    if run_btn:
        detector = get_detector(backend, model_path, conf_thresh)
        monitor = ParkingMonitor(
            zones=zones,
            dwell_threshold_sec=dwell_sec,
            privacy_blur=privacy_blur,
            evidence_dir=EVIDENCE_DIR,
            reports_path=REPORTS_PATH,
        )

        if source_mode in ("Built-in Demo Image", "Upload Local Image"):
            if source_mode == "Built-in Demo Image":
                img = cv2.imread(str(assets["image"]))
            elif uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            else:
                st.warning("Please upload an image first.")
                img = None

            if img is not None:
                dets = detector.detect(img, use_tracker=False)
                # For single-image mode, simulate dwell >= threshold so violations are visible immediately
                res = monitor.process_frame(img, dets, current_time_sec=dwell_sec + 1.0)
                st.session_state["last_slot_statuses"] = res["slot_statuses"]
                frame_placeholder.image(cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB), use_container_width=True)
                with metrics_placeholder.container():
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Open Spots", res["empty_slots"])
                    m2.metric("Occupied Spots", res["occupied_slots"])
                    m3.metric("Total Mapped", res["total_slots"])
                    m4.metric("Active Violations", len(res["active_violations"]))

        else:
            video_path = str(assets["video"])
            if source_mode == "Upload Local Video":
                if uploaded_file is None:
                    st.warning("Please upload a video first.")
                    video_path = ""
                else:
                    tmp_vid = DATA_DIR / "uploaded_input.mp4"
                    tmp_vid.write_bytes(uploaded_file.read())
                    video_path = str(tmp_vid)

            if video_path:
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
                frame_idx = 0
                progress = st.progress(0)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 90)
                last_res = None

                while cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t_sec = frame_idx / fps
                    dets = detector.detect(frame, use_tracker=True)
                    last_res = monitor.process_frame(frame, dets, current_time_sec=t_sec)
                    if frame_idx % 2 == 0:
                        frame_placeholder.image(
                            cv2.cvtColor(last_res["annotated_frame"], cv2.COLOR_BGR2RGB),
                            use_container_width=True,
                        )
                    frame_idx += 1
                    progress.progress(min(1.0, frame_idx / max(1, total_frames)))

                cap.release()
                if last_res is not None:
                    st.session_state["last_slot_statuses"] = last_res["slot_statuses"]
                    with metrics_placeholder.container():
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Open Spots", last_res["empty_slots"])
                        m2.metric("Occupied Spots", last_res["occupied_slots"])
                        m3.metric("Total Mapped", last_res["total_slots"])
                        m4.metric("Confirmed Alerts", sum(1 for v in last_res["active_violations"] if v["confirmed"]))
                st.success("Finished processing local video. Check the Authority Review Queue tab for any captured violations.")

with tab_map:
    st.subheader("Driver Live Open-Spot Map")
    statuses = st.session_state.get("last_slot_statuses", {})
    parkable = [z for z in zones if z.zone_type in ("slot", "handicapped")]

    if not statuses:
        st.info("Run detection in the Live Monitor tab first to populate live slot statuses.")
    else:
        open_ids = [z.id for z in parkable if statuses.get(z.id) == "empty"]
        if open_ids:
            st.success(f"Recommended nearest open spot: **{open_ids[0]}**  ({len(open_ids)} total open)")
        else:
            st.error("Parking lot is currently full.")

        cols = st.columns(4)
        for idx, z in enumerate(parkable):
            state = statuses.get(z.id, "unknown")
            with cols[idx % 4]:
                badge = "🟢 OPEN" if state == "empty" else "🔴 OCCUPIED"
                st.markdown(f"**{z.name}** (`{z.id}`)<br>{badge}", unsafe_allow_html=True)

with tab_review:
    st.subheader("Human-in-the-Loop Authority Review Queue")
    records = load_violations(REPORTS_PATH)
    if not records:
        st.info("No local violations recorded yet. Run the Built-in Demo Video or Image in Live Monitor to generate sample violations.")
    else:
        for rec in reversed(records):
            with st.container(border=True):
                c1, c2, c3 = st.columns([1.4, 2, 1.2])
                with c1:
                    ev_file = Path(rec.evidence_path)
                    if ev_file.exists():
                        st.image(str(ev_file), use_container_width=True)
                with c2:
                    st.markdown(f"### {rec.violation_type} (`{rec.zone_id}`)")
                    st.write(f"**Report ID:** `{rec.violation_id}`  |  **Status:** `{rec.status}`")
                    st.write(f"**Timestamp:** {rec.timestamp}  |  **Dwell:** {rec.dwell_seconds}s")
                    st.write(f"**Detected Plate / Track:** `{rec.plate_text}` (Track #{rec.track_id})")
                with c3:
                    if st.button("Approve & Send to Authority", key=f"approve_{rec.violation_id}", type="primary"):
                        update_violation_status(REPORTS_PATH, rec.violation_id, "Approved & Sent to Authority")
                        st.rerun()
                    if st.button("Dismiss False Alarm", key=f"dismiss_{rec.violation_id}"):
                        update_violation_status(REPORTS_PATH, rec.violation_id, "Dismissed")
                        st.rerun()

        df_export = pd.DataFrame([vars(r) for r in records])
        st.download_button(
            "Download Local Authority Report (CSV)",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name="parking_violations_report.csv",
            mime="text/csv",
        )

with tab_analytics:
    st.subheader("Violation Hotspots & Zone Configuration")
    records = load_violations(REPORTS_PATH)
    if records:
        df = pd.DataFrame([vars(r) for r in records])
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Violations by Type**")
            st.bar_chart(df["violation_type"].value_counts())
        with c2:
            st.write("**Violations by Zone**")
            st.bar_chart(df["zone_id"].value_counts())
    else:
        st.info("No violation analytics yet.")

    st.divider()
    st.write("**Mapped Camera Zones (`data/zones.json`)**")
    zones_json_text = st.text_area(
        "Edit Zone Polygons JSON",
        value=ZONES_PATH.read_text(encoding="utf-8") if ZONES_PATH.exists() else "[]",
        height=240,
    )
    if st.button("Save Zones JSON"):
        try:
            parsed = json.loads(zones_json_text)
            new_zones = [
                ParkingZone(
                    id=z["id"],
                    name=z["name"],
                    zone_type=z["zone_type"],
                    points=[tuple(p) for p in z["points"]],
                )
                for z in parsed
            ]
            save_zones(new_zones, ZONES_PATH)
            st.success("Saved updated zones.json locally.")
        except Exception as exc:
            st.error(f"Invalid JSON: {exc}")
