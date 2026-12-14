from __future__ import annotations

import datetime as dt
import hashlib
import os
import tempfile
import threading
import time
from urllib.request import urlopen
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import boxes_to_drawing, st_canvas


st.set_page_config(page_title="Sentinel-Z", page_icon="◉", layout="wide", initial_sidebar_state="expanded")
MODEL_INFERENCE_LOCK = threading.Lock()

CSS = """
<style>
:root { --ink:#1d1d1f; --muted:#6e6e73; --line:#e5e5ea; --blue:#0071e3; --paper:#f5f5f7;
        --text-color:#1d1d1f; --background-color:#f5f5f7; --secondary-background-color:#fff; }
html, body, [class*="css"] { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:var(--ink); color-scheme:light; }
.stApp, [data-testid="stAppViewContainer"] { background:var(--paper)!important; color:#1d1d1f!important; }
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stRadio"] [role="radiogroup"] { color:#1d1d1f!important; }
.stApp .hero p,.stApp .section-note,.stApp .eyebrow,.stApp .brand-sub,.stApp .metric-label,
.stApp .metric-note,.stApp [data-testid="stCaptionContainer"] { color:#6e6e73!important; }
[data-testid="stHeader"] { background:rgba(245,245,247,.88); }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.4rem; }
.brand { display:flex; align-items:center; gap:12px; padding:4px 4px 24px; }
.brand-mark { width:34px;height:34px;border:1.5px solid #1d1d1f;border-radius:11px;display:grid;place-items:center;font-size:16px; }
.brand-name { font-size:16px;font-weight:650;letter-spacing:-.35px; }
.brand-sub { color:var(--muted);font-size:11px;margin-top:2px; }
.eyebrow { color:var(--muted);font-size:12px;letter-spacing:.04em;margin-bottom:10px; }
.hero { padding:24px 0 20px; }
.hero h1 { font-size:42px;line-height:1.08;letter-spacing:-1.8px;font-weight:650;margin:0 0 12px; }
.hero p { color:var(--muted);font-size:16px;line-height:1.55;max-width:660px;margin:0; }
.metric { background:#fff;border:1px solid var(--line);border-radius:16px;padding:20px 22px;min-height:110px; }
.metric-label { font-size:13px;color:var(--muted);margin-bottom:14px; }
.metric-value { font-size:30px;line-height:1;font-weight:620;letter-spacing:-1px;font-variant-numeric:tabular-nums; }
.metric-note { color:var(--muted);font-size:12px;margin-top:9px; }
.section-title {font-weight:620;font-size:19px;letter-spacing:-.35px;margin:0 0 5px;}
.section-note {color:var(--muted);font-size:13px;margin:0 0 18px;}
.surface {background:#fff;border:1px solid var(--line);border-radius:16px;padding:22px;}
.status-dot {display:inline-block;width:8px;height:8px;border-radius:99px;background:#30a46c;margin-right:8px;}
.mono {font-family:'DM Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums;}
div.stButton > button[kind="primary"] {background:var(--blue);border:0;border-radius:10px;min-height:42px;font-weight:600;}
div.stButton > button {border-radius:10px;min-height:40px;}
[data-testid="stMetric"] {background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px;}
[data-testid="stMetricLabel"] {color:var(--muted);}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;letter-spacing:-.5px;}
div[data-testid="stExpander"] {background:white;border:1px solid var(--line);border-radius:12px;}
div[data-testid="stFileUploader"] section {border:1px dashed #c7c7cc;border-radius:14px;background:#fff;}
div[data-testid="stAlert"] {border-radius:12px;}
button:focus-visible,input:focus-visible {outline:3px solid #99c7ff!important;outline-offset:2px;}
@media (prefers-reduced-motion:no-preference) { button {transition:background-color .14s ease,border-color .14s ease,transform .14s ease;} button:active {transform:scale(.99);} }
@media (max-width:760px) { .hero h1 {font-size:34px;} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def init_state():
    defaults = {"incidents": [], "videos_processed": 0, "people_total": 0, "last_fps": None,
                "last_run": None, "selected_incident": None, "latest_result": None, "active_upload": None,
                "preview_cache_key": None, "preview_frame": None, "analysis_upload_version": 0}
    defaults["zone_percent"] = None
    defaults["zone_canvas_version"] = 0
    defaults["zone_upload_key"] = None
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def page_heading(title: str, description: str):
    st.markdown(f'<div class="hero"><div class="eyebrow">SENTINEL-Z&nbsp;&nbsp; / &nbsp;&nbsp;{title.upper()}</div><h1>{title}</h1><p>{description}</p></div>', unsafe_allow_html=True)


def metric(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def go_to_live_analysis():
    # Button callbacks run before widgets are instantiated on the next rerun,
    # so changing the navigation radio here is safe.
    st.session_state.active_upload = st.session_state.get("overview_upload")
    st.session_state.nav_page = "Live Analysis"


def clear_selected_video():
    st.session_state.active_upload = None
    st.session_state.analysis_upload_version += 1
    st.session_state.preview_cache_key = None
    st.session_state.preview_frame = None
    st.session_state.zone_percent = None
    st.session_state.zone_canvas_version += 1
    st.session_state.zone_upload_key = None


def reset_zone():
    st.session_state.zone_percent = None
    st.session_state.zone_canvas_version += 1


def local_clock_in_range(start: dt.time, end: dt.time, current: dt.time) -> bool:
    return start <= current <= end if start <= end else current >= start or current <= end


@st.cache_resource(show_spinner=False)
def load_person_detector():
    """Load the CPU YOLOX-S COCO model; download its ONNX file once per host."""
    model_dir = Path(tempfile.gettempdir()) / "sentinel-z-models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "object_detection_yolox_2022nov.onnx"
    if not model_path.exists() or model_path.stat().st_size < 5_000_000:
        partial = model_path.with_suffix(".onnx.part")
        url = ("https://huggingface.co/opencv/opencv_zoo/resolve/main/models/"
               "object_detection_yolox/object_detection_yolox_2022nov.onnx")
        try:
            with urlopen(url, timeout=45) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if partial.stat().st_size < 5_000_000:
                raise ValueError("Downloaded detector model is incomplete.")
            os.replace(partial, model_path)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            raise RuntimeError("The person detector could not be downloaded. Check the app host's internet access, then reload and try again.") from exc
    try:
        net = cv2.dnn.readNetFromONNX(str(model_path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net
    except cv2.error as exc:
        raise RuntimeError("The person detector model could not be loaded. Reload the app to retry the download.") from exc


def letterbox_rgb(frame, size=416):
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:new_height, :new_width] = resized
    return canvas, scale, 0, 0


def _detect_people_single(frame, net, threshold):
    """Decode OpenCV Zoo YOLOX-S output and keep confident COCO people only."""
    input_size = 640
    model_image, scale, _, _ = letterbox_rgb(frame, input_size)
    blob = np.transpose(model_image.astype(np.float32), (2, 0, 1))[None, ...]
    with MODEL_INFERENCE_LOCK:
        net.setInput(blob)
        raw = np.asarray(net.forward(net.getUnconnectedOutLayersNames())[0]).squeeze(axis=0)
    if raw.ndim != 2 or raw.shape[1] < 85:
        raise RuntimeError("YOLOX returned unexpected output shapes; reload the app to refresh its model.")

    grids, strides = [], []
    for stride in (8, 16, 32):
        grid_size = input_size // stride
        gx, gy = np.meshgrid(np.arange(grid_size), np.arange(grid_size))
        grids.append(np.stack((gx, gy), axis=-1).reshape(-1, 2))
        strides.append(np.full((grid_size * grid_size, 1), stride, dtype=np.float32))
    grid = np.concatenate(grids).astype(np.float32)
    expanded_strides = np.concatenate(strides)
    if len(raw) != len(grid):
        raise RuntimeError("YOLOX returned an unexpected number of anchors; reload the app to refresh its model.")

    centers = (raw[:, :2] + grid) * expanded_strides
    sizes = np.exp(np.clip(raw[:, 2:4], -10, 10)) * expanded_strides
    scores = raw[:, 4] * raw[:, 5]  # objectness × COCO person probability
    eligible = scores >= threshold
    if not np.any(eligible):
        return []
    centers, sizes, scores = centers[eligible], sizes[eligible], scores[eligible]
    boxes = np.column_stack((centers[:, 0] - sizes[:, 0] / 2,
                             centers[:, 1] - sizes[:, 1] / 2,
                             sizes[:, 0], sizes[:, 1]))
    chosen = cv2.dnn.NMSBoxes(boxes.tolist(), scores.astype(float).tolist(), threshold, 0.45)
    if len(chosen) == 0:
        return []
    detections = []
    for i in np.asarray(chosen).reshape(-1):
        x, y, w, h = boxes[int(i)]
        x1 = int(np.clip(x / scale, 0, frame.shape[1]))
        y1 = int(np.clip(y / scale, 0, frame.shape[0]))
        x2 = int(np.clip((x + w) / scale, 0, frame.shape[1]))
        y2 = int(np.clip((y + h) / scale, 0, frame.shape[0]))
        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2 - x1, y2 - y1, float(scores[int(i)])))
    return detections


def detect_people(frame, net, threshold, detail_scan=True):
    """Detect at full frame, then scan overlapping crops for small people."""
    detections = _detect_people_single(frame, net, threshold)
    if not detail_scan or min(frame.shape[:2]) < 480:
        return detections
    # Crowd footage often has tiny people. Cropping enlarges them before the model's
    # fixed 416px input. The optional detail scan trades speed for recall.
    height, width = frame.shape[:2]
    mid_x, mid_y = width // 2, height // 2
    overlap_x, overlap_y = width // 10, height // 10
    regions = [
        (0, 0, min(width, mid_x + overlap_x), min(height, mid_y + overlap_y)),
        (max(0, mid_x - overlap_x), 0, width, min(height, mid_y + overlap_y)),
        (0, max(0, mid_y - overlap_y), min(width, mid_x + overlap_x), height),
        (max(0, mid_x - overlap_x), max(0, mid_y - overlap_y), width, height),
    ]
    for left, top, right, bottom in regions:
        crop = frame[top:bottom, left:right]
        for x, y, w, h, score in _detect_people_single(crop, net, threshold):
            detections.append((x + left, y + top, w, h, score))
    if not detections:
        return []
    boxes = [[x, y, w, h] for x, y, w, h, _ in detections]
    scores = [float(d[4]) for d in detections]
    keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.45)
    return [detections[int(i)] for i in np.asarray(keep).reshape(-1)] if len(keep) else []


def detect_people_in_zone(frame, net, threshold, detail_scan, zone_px):
    """Run the person model on the selected zone and restore frame coordinates."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = zone_px
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return []
    crop = frame[y1:y2, x1:x2]
    return [(x + x1, y + y1, w, h, score)
            for x, y, w, h, score in detect_people(crop, net, threshold, detail_scan)]


def zone_has_motion(previous_gray, current_gray, zone_px):
    """Use frame-to-frame change as a cue; it never classifies an object as a person."""
    if previous_gray is None or zone_px is None:
        return False
    x1, y1, x2, y2 = zone_px
    height, width = current_gray.shape[:2]
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return False
    before = previous_gray[y1:y2, x1:x2]
    after = current_gray[y1:y2, x1:x2]
    difference = cv2.absdiff(before, after)
    _, mask = cv2.threshold(difference, 22, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    changed_pixels = cv2.countNonZero(mask)
    return changed_pixels >= max(24, int(mask.size * 0.0015))


def preview_key(upload):
    data = upload.getbuffer()
    sample = bytes(data[:8192]) + bytes(data[-8192:])
    return (upload.name, upload.size, hashlib.sha256(sample).hexdigest())


def get_preview_frame(upload):
    key = preview_key(upload)
    if st.session_state.get("preview_cache_key") == key and st.session_state.get("preview_frame") is not None:
        return st.session_state.preview_frame
    suffix = Path(upload.name).suffix or ".mp4"
    temp_path = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(upload.getbuffer())
        temp_path = temp_file.name
    cap = cv2.VideoCapture(temp_path)
    ok, frame = False, None
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)
    if not ok:
        raise ValueError("The first video frame could not be read. Try exporting the clip as MP4 (H.264) and uploading it again.")
    st.session_state.preview_cache_key = key
    st.session_state.preview_frame = frame
    return frame


def draw_zone_preview(frame, zone):
    x1, y1, x2, y2 = zone
    height, width = frame.shape[:2]
    x1, x2 = int(x1 * width / 100), int(x2 * width / 100)
    y1, y2 = int(y1 * height / 100), int(y2 * height / 100)
    shown = frame.copy()
    if x1 < x2 and y1 < y2:
        tint = shown.copy()
        cv2.rectangle(tint, (x1, y1), (x2, y2), (25, 145, 235), -1)
        cv2.addWeighted(tint, 0.15, shown, 0.85, 0, shown)
        cv2.rectangle(shown, (x1, y1), (x2, y2), (25, 145, 235), 3)
        cv2.putText(shown, "RESTRICTED ZONE", (x1 + 8, max(24, y1 + 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 145, 235), 2, cv2.LINE_AA)
    return cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)


def zone_canvas(upload, frame):
    """Show the video frame itself as a rectangle drawing surface."""
    height, width = frame.shape[:2]
    upload_key = preview_key(upload)[2]
    if st.session_state.zone_upload_key != upload_key:
        st.session_state.zone_upload_key = upload_key
        st.session_state.zone_percent = None
        st.session_state.zone_canvas_version += 1
    display_width = max(1, min(width, 760, round(520 * width / height)))
    display_height = max(1, round(height * display_width / width))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    background = Image.fromarray(cv2.resize(rgb, (display_width, display_height)))
    zone = st.session_state.zone_percent
    initial_boxes = []
    if zone:
        left, top, right, bottom = zone
        initial_boxes = [{
            "label": "Restricted zone",
            "left": left * display_width / 100,
            "top": top * display_height / 100,
            "width": (right - left) * display_width / 100,
            "height": (bottom - top) * display_height / 100,
        }]
    initial = boxes_to_drawing(
        initial_boxes, stroke_color="#0071e3", stroke_width=3,
        fill_color="rgba(0,113,227,0.08)",
    )
    result = st_canvas(
        fill_color="rgba(0,113,227,0.08)", stroke_color="#0071e3", stroke_width=3,
        background_image=background, background_image_fit="stretch",
        drawing_mode="labeled_rect", label="Restricted zone", update_streamlit=True,
        height=display_height, width=display_width, initial_drawing=initial,
        return_image_data=False, disabled=bool(zone),
        key=f"zone_{preview_key(upload)[2]}_{st.session_state.zone_canvas_version}",
    )
    boxes = result.boxes
    if not boxes and result.json_data:
        # Tolerate a plain rect if the component returns one from an older
        # browser session or a drawing created before the labeled tool was set.
        for obj in result.json_data.get("objects", []):
            if str(obj.get("type", "")).lower() not in {"rect", "labeledrect"}:
                continue
            width_px = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
            height_px = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
            x = float(obj.get("left", 0))
            y = float(obj.get("top", 0))
            if obj.get("originX") == "center": x -= width_px / 2
            elif obj.get("originX") == "right": x -= width_px
            if obj.get("originY") == "center": y -= height_px / 2
            elif obj.get("originY") == "bottom": y -= height_px
            boxes.append({"left": x, "top": y, "width": width_px, "height": height_px})
    if boxes:
        # Keep exactly one user-drawn zone. The canvas is locked after this
        # selection; Reset zone explicitly clears it for another selection.
        box = boxes[-1]
        x1 = float(box["left"])
        y1 = float(box["top"])
        x2 = x1 + float(box["width"])
        y2 = y1 + float(box["height"])
        zone = (max(0, min(100, x1 * 100 / display_width)),
                max(0, min(100, y1 * 100 / display_height)),
                max(0, min(100, x2 * 100 / display_width)),
                max(0, min(100, y2 * 100 / display_height)))
        if st.session_state.zone_percent is None:
            st.session_state.zone_percent = zone
            st.session_state.zone_canvas_version += 1
            st.rerun()
    return st.session_state.zone_percent


def analyze_video(upload, settings, preview, progress, status):
    suffix = Path(upload.name).suffix or ".mp4"
    temp_path = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.getbuffer())
        temp_path = tmp.name
    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        Path(temp_path).unlink(missing_ok=True)
        raise ValueError("This video could not be opened. Try an MP4 or MOV file with a supported video codec.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps_src if fps_src else 0
    if not width or not height:
        cap.release(); Path(temp_path).unlink(missing_ok=True)
        raise ValueError("The video has no readable frames.")

    zone = settings.get("zone")
    if zone is not None:
        zx1, zy1, zx2, zy2 = zone
        zone_px = (int(zx1 * width / 100), int(zy1 * height / 100), int(zx2 * width / 100), int(zy2 * height / 100))
    else:
        zone_px = None
    frame_i = 0
    people_seen = 0
    unique_tracks = set()
    next_track_id = 0
    run_incidents = []
    loiter_start = {}
    active_event_keys = set()
    previous_gray = None
    last_zone_scan = None
    start_time = time.perf_counter()
    max_frames = settings["max_frames"]
    try:
        detector = load_person_detector()
        while frame_i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now_seconds = (frame_i - 1) / fps_src if fps_src else (frame_i - 1) / 10
            zone_scan_skipped = False
            if settings.get("motion_first", True) and zone_px:
                current_gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                moving = zone_has_motion(previous_gray, current_gray, zone_px)
                previous_gray = current_gray
                # Motion starts a zone-only person-model check. A timed rescan
                # catches people who pause or move too slowly to create motion.
                should_scan_zone = moving or last_zone_scan is None or now_seconds - last_zone_scan >= 0.75
                boxes = (detect_people_in_zone(frame, detector, settings["confidence"],
                                               settings["detail_scan"], zone_px)
                         if should_scan_zone else [])
                zone_scan_skipped = not should_scan_zone
                if should_scan_zone:
                    last_zone_scan = now_seconds
            else:
                boxes = detect_people(frame, detector, settings["confidence"], settings["detail_scan"])
            people_seen += len(boxes)
            # Video files rarely carry a trustworthy capture timestamp. Use the
            # clip timeline from midnight rather than inventing a capture time.
            current_clock = (dt.datetime.combine(dt.date.today(), dt.time()) + dt.timedelta(seconds=now_seconds)).time()
            restricted_now = settings["hours_enabled"] and local_clock_in_range(settings["hours_start"], settings["hours_end"], current_clock)
            x1, y1, x2, y2 = zone_px if zone_px else (0, 0, 0, 0)
            current_event_keys = set()
            logged_event_keys = set()
            for old_id, track in list(loiter_start.items()):
                if now_seconds - track[3] > 1.5:
                    del loiter_start[old_id]
            assigned_track_ids = set()
            if zone_px:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (225, 130, 40), 2)
            for x, y, w, h, conf in boxes:
                cx, cy = x + w // 2, y + h // 2
                available_tracks = [track_id for track_id in loiter_start if track_id not in assigned_track_ids]
                track_key = min(available_tracks, key=lambda k: abs(loiter_start[k][0]-cx)+abs(loiter_start[k][1]-cy), default=-1)
                if track_key >= 0 and abs(loiter_start[track_key][0]-cx) < 90 and abs(loiter_start[track_key][1]-cy) < 120:
                    tid = track_key
                    loiter_start[tid] = (int(.7*loiter_start[tid][0]+.3*cx), int(.7*loiter_start[tid][1]+.3*cy), loiter_start[tid][2], now_seconds)
                else:
                    next_track_id += 1
                    tid = next_track_id
                    loiter_start[tid] = (cx, cy, now_seconds, now_seconds)
                unique_tracks.add(tid)
                assigned_track_ids.add(tid)
                inside = bool(zone_px and x1 <= cx <= x2 and y1 <= cy <= y2)
                reasons = []
                if inside:
                    reasons.append("Restricted zone entry")
                if restricted_now:
                    reasons.append("Restricted hours presence")
                if now_seconds - loiter_start[tid][2] >= settings["loiter"]:
                    reasons.append("Extended presence")
                event_kind = ", ".join(reasons)
                event_key = (tid, event_kind)
                if event_kind:
                    current_event_keys.add(event_key)
                if event_kind and event_key not in active_event_keys and event_key not in logged_event_keys:
                    shown_time = str(dt.timedelta(seconds=int(now_seconds)))
                    rgb = (195, 64, 56) if restricted_now else (210, 129, 32)
                    annotated = frame.copy()
                    if zone_px:
                        cv2.rectangle(annotated, (x1,y1), (x2,y2), (225,130,40), 2)
                    cv2.rectangle(annotated, (x,y), (x+w,y+h), rgb, 2)
                    run_incidents.append({"time": shown_time, "seconds": now_seconds, "category": event_kind,
                                          "explanation": f"Person detected with {conf:.0%} confidence.", "tracking_id": f"P-{tid:03d}",
                                          "status": "New", "evidence": Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))})
                    logged_event_keys.add(event_key)
                color = (195,64,56) if event_kind else (55,145,100)
                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, f"Person {conf:.0%}", (x,max(18,y-7)), cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
            if not zone_scan_skipped:
                active_event_keys = current_event_keys
            if frame_i % 4 == 0 or frame_i == 1:
                preview.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                elapsed = max(.001, time.perf_counter()-start_time)
                rate = frame_i / elapsed
                progress.progress(min(frame_i / max_frames, .99))
                status.markdown(f'<span class="status-dot"></span>Analyzing&nbsp;&nbsp; · &nbsp;&nbsp;Frame <span class="mono">{frame_i:,}</span> / {max_frames:,}&nbsp;&nbsp; · &nbsp;&nbsp;<span class="mono">{rate:.1f} FPS</span>', unsafe_allow_html=True)
        cap.release()
        elapsed = max(.001, time.perf_counter()-start_time)
        final_fps = frame_i / elapsed
        progress.progress(1.0)
        return {"incidents": run_incidents, "people": people_seen, "unique_people": len(unique_tracks), "frames": frame_i, "fps": final_fps,
                "duration": duration, "source_fps": fps_src, "width": width, "height": height}
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)


def render_overview():
    page_heading("Intelligent surveillance. Clear decisions.", "Sentinel-Z identifies people in video and flags activity that matches your configured security rules. Video is processed by the computer or hosting service running this app.")
    cols = st.columns(4, gap="medium")
    values = [("Videos processed", f"{st.session_state.videos_processed}", "This session"),
              ("Security events", f"{len(st.session_state.incidents)}", "Generated by your rules"),
              ("Estimated people", f"{st.session_state.last_run['unique_people'] if st.session_state.last_run else 0}", "Approximate tracks in latest run"),
              ("Processing speed", f"{st.session_state.last_fps:.1f} FPS" if st.session_state.last_fps else "—", "Most recent analysis")]
    for col, item in zip(cols, values):
        with col: metric(*item)
    st.write("")
    st.markdown('<div class="section-title">Start with a video</div><div class="section-note">Choose a clip to analyze against your current rules.</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="overview_upload", label_visibility="collapsed")
    if upload:
        st.session_state.active_upload = upload
        st.caption(f"Ready to analyze · {upload.name} · {upload.size / 1_000_000:.1f} MB")
        st.button("Open live analysis", type="primary", on_click=go_to_live_analysis)
    if st.session_state.last_run:
        st.write("")
        r=st.session_state.last_run
        st.caption(f"Latest analysis · {r['frames']:,} frames · {r['width']} × {r['height']} · {r['fps']:.1f} FPS")
    if not st.session_state.incidents:
        st.info("No security events yet. Events appear here after a video triggers one of your configured rules.")


def render_analysis(settings):
    page_heading("Live analysis", "Upload a clip, review the annotated detections, and see rule-triggered events as they are found.")
    left, right = st.columns([1.7, 1], gap="large")
    with right:
        st.markdown('<div class="section-title">Analysis settings</div><div class="section-note">Applied to the next run.</div>', unsafe_allow_html=True)
        confidence = st.slider("Person confidence threshold", .40, .90, .45, .05, format="%.2f", help="Higher values reduce false detections; lower values can find weaker or distant people.")
        detail_scan = st.toggle("Improve small-person detection", value=True, help="Scans overlapping image crops to enlarge distant people. This takes longer per frame.")
        st.markdown("**Restricted zone**")
        st.caption("Draw one rectangle on the video frame. It saves and locks after the first drag; use Reset zone only if you want to redraw it.")
        motion_first = st.toggle("Check movement in the zone first", value=True,
                                 help="Movement starts a person-model check inside the zone. The app also rescans every 0.75 seconds so a person who pauses can still be detected.")
        loiter = st.number_input("Loitering duration (seconds)", min_value=1, max_value=3600, value=15, step=1)
        hours_enabled = st.toggle("Enable restricted hours", value=False)
        start=dt.time(22,0); end=dt.time(6,0)
        if hours_enabled:
            aa,bb=st.columns(2)
            with aa: start=st.time_input("From",value=dt.time(22,0))
            with bb: end=st.time_input("Until",value=dt.time(6,0))
            st.caption("Schedule checks use the clip timeline, starting at 00:00:00, because uploads do not reliably include capture time.")
        max_frames = st.select_slider("Frame processing limit", options=[300, 600, 1200, 2400, 6000], value=1200, format_func=lambda x:f"{x:,} frames")
        settings={"confidence":confidence,"detail_scan":detail_scan,"loiter":loiter,"hours_enabled":hours_enabled,
                  "hours_start":start,"hours_end":end,"max_frames":max_frames,"motion_first":motion_first}
    with left:
        if st.session_state.active_upload is None:
            upload_key = f"analysis_upload_{st.session_state.analysis_upload_version}"
            uploaded=st.file_uploader("Choose video",type=["mp4","mov","avi","mkv"], key=upload_key, label_visibility="collapsed")
            if uploaded is not None:
                st.session_state.active_upload=uploaded
        upload=st.session_state.active_upload
        if upload is None:
            st.markdown('<div class="surface"><div class="section-title">Video preview</div><div class="section-note">Your annotated video will appear here during processing.</div></div>',unsafe_allow_html=True)
        else:
            name_col, change_col = st.columns([4, 1])
            with name_col: st.caption(f"Selected video · {upload.name} · {upload.size / 1_000_000:.1f} MB")
            with change_col: st.button("Change video", on_click=clear_selected_video)
            try:
                first_frame = get_preview_frame(upload)
                zone = zone_canvas(upload, first_frame)
                st.caption("Draw one rectangle on the frame. It saves and locks after the first drag so extra boxes cannot stack on top of it.")
                st.button("Reset zone", on_click=reset_zone)
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))
                zone = st.session_state.zone_percent
            if zone is None:
                st.info("No restricted zone is saved. Analysis can still run on the full frame.")
                x1=y1=x2=y2=0
            else:
                x1,y1,x2,y2=zone
            valid_zone = zone is not None and x1 < x2 and y1 < y2
            if not valid_zone:
                zone = None
                st.caption("No usable zone was received. Analysis will still run over the full frame, without a zone-entry rule.")
            settings["zone"] = zone
            run=st.button("Start analysis",type="primary",use_container_width=False)
            preview=st.empty(); status=st.empty(); progress=st.progress(0)
            if run:
                try:
                    with st.status("Starting analysis…", expanded=True) as run_status:
                        run_status.write("Loading the person detector. The first run may take longer while the model downloads.")
                        result=analyze_video(upload,settings,preview,progress,status)
                        run_status.update(label="Analysis finished", state="complete", expanded=False)
                    st.session_state.videos_processed += 1
                    st.session_state.people_total += result["unique_people"]
                    st.session_state.last_fps=result["fps"]
                    st.session_state.last_run=result
                    st.session_state.incidents.extend(result["incidents"])
                    st.session_state.latest_result=result
                    st.success(f"Analysis complete · {result['frames']:,} frames · about {result['unique_people']} tracked people · {len(result['incidents'])} security events · {result['fps']:.1f} FPS")
                    st.caption(f"{result['people']:,} person boxes were detected across all frames; repeated detections of the same person are included in that diagnostic total.")
                    if result["people"] == 0:
                        st.warning("No people were detected, even after the detail scan. Very small, blurred, dark, or heavily compressed people can still be missed. Try lowering the confidence threshold, or use a clearer/larger clip.")
                    elif not result["incidents"] and zone is None:
                        st.info("People were detected. No zone-entry rule was applied because no restricted zone was selected.")
                    elif not result["incidents"]:
                        st.info("People were detected, but none entered the selected zone or triggered another configured rule.")
                except (ValueError, cv2.error) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Analysis could not be completed: {exc}")


def render_incidents():
    page_heading("Incidents", "Review rule-triggered events from videos processed in this session.")
    events=st.session_state.incidents
    if not events:
        st.info("Your incident history is empty. Events are added when an analyzed video matches a security rule.")
        return
    rows=[{"Time":e["time"],"Category":e["category"],"Explanation":e["explanation"],"Tracking ID":e["tracking_id"],"Review":e["status"]} for e in reversed(events)]
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True,column_config={"Time":st.column_config.TextColumn(width="small"),"Category":st.column_config.TextColumn(width="medium"),"Explanation":st.column_config.TextColumn(width="large"),"Tracking ID":st.column_config.TextColumn(width="small"),"Review":st.column_config.TextColumn(width="small")})
    st.markdown('<div class="section-title">Evidence</div><div class="section-note">Select an event to inspect the captured frame.</div>',unsafe_allow_html=True)
    choices=list(range(len(events)-1,-1,-1))
    selected=st.selectbox("Incident",choices,format_func=lambda i:f"{events[i]['time']} · {events[i]['category']} · {events[i]['tracking_id']}",label_visibility="collapsed")
    event=events[selected]
    st.image(event["evidence"],caption=f"Frame at {event['time']} · {event['explanation']}",use_container_width=True)
    if st.button("Mark as reviewed"):
        st.session_state.incidents[selected]["status"]="Reviewed"
        st.rerun()


def render_evaluation():
    page_heading("Evaluation", "A transparent view of what this session has processed and what can be measured.")
    r=st.session_state.last_run
    if not r:
        st.info("Process a video to see available runtime measurements. Precision, recall, F1, false alarms, and missed events require labeled ground truth, which is not configured.")
        return
    cols=st.columns(4)
    for col,(label,val,help_text) in zip(cols,[("Frames processed",f"{r['frames']:,}","Frames read from the uploaded clip"),("Processing speed",f"{r['fps']:.1f} FPS","Measured end-to-end during this run"),("Estimated people",f"{r['unique_people']:,}","Approximate tracks in this run"),("Rule events",f"{len(r['incidents']):,}","Events generated by this run")]):
        with col: st.metric(label,val,help=help_text)
    st.write("")
    st.markdown('<div class="section-title">Ground-truth metrics</div><div class="section-note">Quality metrics need labeled video with known people and event times.</div>',unsafe_allow_html=True)
    st.caption("Precision, recall, F1-score, false alarms, and missed events are not shown because no labeled ground truth is available. This keeps the evaluation honest.")
    st.markdown('<div class="section-title">Run details</div>',unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{"Measure":"Resolution","Value":f"{r['width']} × {r['height']}"},{"Measure":"Frames processed","Value":f"{r['frames']:,}"},{"Measure":"Source frame rate","Value":f"{r['source_fps']:.2f} FPS" if r['source_fps'] else "Unknown"},{"Measure":"Measured processing rate","Value":f"{r['fps']:.2f} FPS"},{"Measure":"Video duration","Value":f"{r['duration']:.1f} seconds" if r['duration'] else "Unknown"}],columns=["Measure","Value"]),hide_index=True,use_container_width=True)


def render_settings():
    page_heading("Settings", "Understand how Sentinel-Z processes video and manage this session.")
    st.markdown('<div class="section-title">Detection</div>',unsafe_allow_html=True)
    st.write("Person detection uses OpenCV DNN with the YOLOX-S model trained on COCO. The model downloads from OpenCV Zoo the first time the app starts. Video files are processed by the computer or hosting service running the app; temporary copies are deleted after each run.")
    st.caption("The app filters by person class, confidence, and overlapping boxes. Small or obscured people and unusual camera angles can still be missed; detections and track counts are estimates and should be reviewed.")
    st.markdown('<div class="section-title">Session data</div>',unsafe_allow_html=True)
    st.write(f"{st.session_state.videos_processed} videos processed · {len(st.session_state.incidents)} events · Session data is stored in memory until the app restarts.")
    if st.button("Clear session history"):
        st.session_state.incidents=[]; st.session_state.videos_processed=0; st.session_state.people_total=0
        st.session_state.last_fps=None; st.session_state.last_run=None; st.session_state.latest_result=None
        st.success("Session history cleared.")


def main():
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-mark">◉</div><div><div class="brand-name">Sentinel-Z</div><div class="brand-sub">Video security analysis</div></div></div>',unsafe_allow_html=True)
        pages=["Overview","Live Analysis","Incidents","Evaluation","Settings"]
        current=st.session_state.get("nav_page",st.session_state.get("page","Overview"))
        if current not in pages: current="Overview"
        page=st.radio("Navigation",pages,index=pages.index(current),key="nav_page",label_visibility="collapsed")
        st.session_state.page=page
        st.markdown("<div style='height:28px'></div><div class='eyebrow'>THIS SESSION</div><div style='font-size:13px;color:#6e6e73'><span class='status-dot'></span>Ready for analysis</div>",unsafe_allow_html=True)
    settings={}
    if page=="Overview": render_overview()
    elif page=="Live Analysis": render_analysis(settings)
    elif page=="Incidents": render_incidents()
    elif page=="Evaluation": render_evaluation()
    else: render_settings()


main()
