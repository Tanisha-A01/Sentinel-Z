from __future__ import annotations

import datetime as dt
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


st.set_page_config(page_title="Sentinel-Z", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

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
                "last_run": None, "selected_incident": None, "latest_result": None, "active_upload": None}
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


def local_clock_in_range(start: dt.time, end: dt.time, current: dt.time) -> bool:
    return start <= current <= end if start <= end else current >= start or current <= end


def detect_people(frame, hog, threshold):
    rects, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
    found = []
    for (x, y, w, h), score in zip(rects, weights):
        detector_score = float(score)
        if detector_score >= threshold:
            found.append((int(x), int(y), int(w), int(h), detector_score))
    return found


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

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    zone = settings["zone"]
    zx1, zy1, zx2, zy2 = zone
    zone_px = (int(zx1 * width / 100), int(zy1 * height / 100), int(zx2 * width / 100), int(zy2 * height / 100))
    frame_i = 0
    people_seen = 0
    run_incidents = []
    loiter_start = {}
    active_event_keys = set()
    start_time = time.perf_counter()
    max_frames = settings["max_frames"]
    try:
        while frame_i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            boxes = detect_people(frame, hog, settings["score_threshold"])
            people_seen += len(boxes)
            now_seconds = (frame_i - 1) / fps_src if fps_src else (frame_i - 1) / 10
            # Video files rarely carry a trustworthy capture timestamp. Use the
            # clip timeline from midnight rather than inventing a capture time.
            current_clock = (dt.datetime.combine(dt.date.today(), dt.time()) + dt.timedelta(seconds=now_seconds)).time()
            restricted_now = settings["hours_enabled"] and local_clock_in_range(settings["hours_start"], settings["hours_end"], current_clock)
            x1, y1, x2, y2 = zone_px
            current_event_keys = set()
            logged_event_keys = set()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (225, 130, 40), 2)
            for x, y, w, h, conf in boxes:
                cx, cy = x + w // 2, y + h // 2
                track_key = min(range(len(loiter_start)), key=lambda k: abs(loiter_start[k][0]-cx)+abs(loiter_start[k][1]-cy), default=-1)
                if track_key >= 0 and abs(loiter_start[track_key][0]-cx) < 90 and abs(loiter_start[track_key][1]-cy) < 120:
                    tid = track_key
                    loiter_start[tid] = (int(.7*loiter_start[tid][0]+.3*cx), int(.7*loiter_start[tid][1]+.3*cy), loiter_start[tid][2])
                else:
                    tid = max(loiter_start.keys(), default=0) + 1
                    loiter_start[tid] = (cx, cy, now_seconds)
                inside = x1 <= cx <= x2 and y1 <= cy <= y2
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
                    cv2.rectangle(annotated, (x1,y1), (x2,y2), (225,130,40), 2)
                    cv2.rectangle(annotated, (x,y), (x+w,y+h), rgb, 2)
                    run_incidents.append({"time": shown_time, "seconds": now_seconds, "category": event_kind,
                                          "explanation": f"Person detection score {conf:.2f}.", "tracking_id": f"P-{tid:03d}",
                                          "status": "New", "evidence": Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))})
                    logged_event_keys.add(event_key)
                color = (195,64,56) if event_kind else (55,145,100)
                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, f"Person · score {conf:.2f}", (x,max(18,y-7)), cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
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
        return {"incidents": run_incidents, "people": people_seen, "frames": frame_i, "fps": final_fps,
                "duration": duration, "source_fps": fps_src, "width": width, "height": height}
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)


def render_overview():
    page_heading("Intelligent surveillance. Clear decisions.", "Sentinel-Z identifies people in video and flags activity that matches your configured security rules. Video is processed by the computer or hosting service running this app.")
    cols = st.columns(4, gap="medium")
    values = [("Videos processed", f"{st.session_state.videos_processed}", "This session"),
              ("Security events", f"{len(st.session_state.incidents)}", "Generated by your rules"),
              ("People detected", f"{st.session_state.people_total}", "Detection instances"),
              ("Processing speed", f"{st.session_state.last_fps:.1f} FPS" if st.session_state.last_fps else "—", "Most recent analysis")]
    for col, item in zip(cols, values):
        with col: metric(*item)
    st.write("")
    st.markdown('<div class="section-title">Start with a video</div><div class="section-note">Choose a clip to analyze against your current rules.</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="overview_upload", label_visibility="collapsed")
    if upload:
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
        score_threshold = st.slider("Detection score threshold", .10, .90, .35, .05, format="%.2f", help="HOG detector scores are not probabilities. Higher values keep stronger detections.")
        st.markdown("**Restricted zone**")
        st.caption("Set the zone as percentages of the video frame.")
        a,b=st.columns(2)
        with a: x1=st.number_input("Left",0,99,10,key="zx1")
        with b: y1=st.number_input("Top",0,99,10,key="zy1")
        c,d=st.columns(2)
        with c: x2=st.number_input("Right",1,100,45,key="zx2")
        with d: y2=st.number_input("Bottom",1,100,90,key="zy2")
        loiter = st.number_input("Loitering duration (seconds)", min_value=1, max_value=3600, value=15, step=1)
        hours_enabled = st.toggle("Enable restricted hours", value=False)
        start=dt.time(22,0); end=dt.time(6,0)
        if hours_enabled:
            aa,bb=st.columns(2)
            with aa: start=st.time_input("From",value=dt.time(22,0))
            with bb: end=st.time_input("Until",value=dt.time(6,0))
            st.caption("Schedule checks use the clip timeline, starting at 00:00:00, because uploads do not reliably include capture time.")
        max_frames = st.select_slider("Frame processing limit", options=[300, 600, 1200, 2400, 6000], value=1200, format_func=lambda x:f"{x:,} frames")
        settings={"score_threshold":score_threshold,"zone":(x1,y1,x2,y2),"loiter":loiter,"hours_enabled":hours_enabled,
                  "hours_start":start,"hours_end":end,"max_frames":max_frames}
    with left:
        uploaded=st.file_uploader("Choose video",type=["mp4","mov","avi","mkv"], key="analysis_upload", label_visibility="collapsed")
        if uploaded is not None:
            st.session_state.active_upload=uploaded
        upload=uploaded or st.session_state.active_upload
        if not upload:
            st.markdown('<div class="surface"><div class="section-title">Video preview</div><div class="section-note">Your annotated video will appear here during processing.</div></div>',unsafe_allow_html=True)
        else:
            st.caption(f"{upload.name} · {upload.size / 1_000_000:.1f} MB")
            if x1 >= x2 or y1 >= y2:
                st.error("Zone boundaries are invalid. Right must be greater than left, and bottom greater than top.")
            run=st.button("Start analysis",type="primary",disabled=(x1>=x2 or y1>=y2),use_container_width=False)
            preview=st.empty(); status=st.empty(); progress=st.progress(0)
            if run:
                try:
                    with st.spinner("Preparing person detector…"):
                        result=analyze_video(upload,settings,preview,progress,status)
                    st.session_state.videos_processed += 1
                    st.session_state.people_total += result["people"]
                    st.session_state.last_fps=result["fps"]
                    st.session_state.last_run=result
                    st.session_state.incidents.extend(result["incidents"])
                    st.session_state.latest_result=result
                    st.success(f"Analysis complete · {result['frames']:,} frames · {result['people']} person detections · {len(result['incidents'])} security events · {result['fps']:.1f} FPS")
                    if not result["incidents"]:
                        st.info("No configured security rules were triggered in this clip.")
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
    for col,(label,val,help_text) in zip(cols,[("Frames processed",f"{r['frames']:,}","Frames read from the uploaded clip"),("Processing speed",f"{r['fps']:.1f} FPS","Measured end-to-end during this run"),("Person detections",f"{st.session_state.people_total:,}","Detection instances across this session"),("Rule events",f"{len(st.session_state.incidents):,}","Events generated by configured rules")]):
        with col: st.metric(label,val,help=help_text)
    st.write("")
    st.markdown('<div class="section-title">Ground-truth metrics</div><div class="section-note">Quality metrics need labeled video with known people and event times.</div>',unsafe_allow_html=True)
    st.caption("Precision, recall, F1-score, false alarms, and missed events are not shown because no labeled ground truth is available. This keeps the evaluation honest.")
    st.markdown('<div class="section-title">Run details</div>',unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{"Measure":"Resolution","Value":f"{r['width']} × {r['height']}"},{"Measure":"Frames processed","Value":f"{r['frames']:,}"},{"Measure":"Source frame rate","Value":f"{r['source_fps']:.2f} FPS" if r['source_fps'] else "Unknown"},{"Measure":"Measured processing rate","Value":f"{r['fps']:.2f} FPS"},{"Measure":"Video duration","Value":f"{r['duration']:.1f} seconds" if r['duration'] else "Unknown"}],columns=["Measure","Value"]),hide_index=True,use_container_width=True)


def render_settings():
    page_heading("Settings", "Understand how Sentinel-Z processes video and manage this session.")
    st.markdown('<div class="section-title">Detection</div>',unsafe_allow_html=True)
    st.write("Person detection uses OpenCV’s built-in HOG pedestrian detector. Video files are processed by the computer or hosting service running the app; temporary copies are deleted after each run.")
    st.caption("This classical detector may miss people in crowded, distant, or low-light footage. Results are advisory and should be reviewed by a person.")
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
