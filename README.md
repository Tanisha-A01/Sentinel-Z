# Sentinel-Z

A Streamlit video analysis app with a dark security-operations interface. It uses OpenCV DNN with the YOLOX-S model trained on COCO, filters results to the person class, draws detections and restricted-zone overlays, and records events when a detection intersects configured rules. When run locally, processing happens on your computer; when deployed to Streamlit Community Cloud, uploaded clips are processed by the hosted app.

## Run locally

Use Python 3.10 or newer. The drawable-canvas dependency and current Streamlit components require Python 3.10+ and Streamlit 1.53+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload an MP4, MOV, AVI, or MKV on **Overview** or **Video Analysis**. Draw the restricted zone directly on the video frame with the rectangle canvas. By default, frame changes inside that zone trigger a person-model check of the zone; the app also rescans it every 0.75 seconds to catch people who pause. Motion alone never counts as a person. Rules flag restricted-zone entry, optional restricted-hours presence, and a person remaining in view beyond the configured duration. The frame limit bounds processing time. Metrics and evidence are held in the current Streamlit session; they are cleared when the app restarts.

The interface includes a measured overview, frame-level detection activity, confidence-band counts, incident filters, CSV export, and downloadable evidence frames. Incident priority is mapped transparently from the configured rule: restricted-hours presence is Critical, zone entry is High, and extended presence is Medium. Session history is kept in memory and is not persistent across restarts.

## Detection and evaluation notes

The app downloads the YOLOX-S ONNX model from OpenCV Zoo on the first analysis and caches it on the app host. The optional small-person detail scan runs the full frame and four overlapping crops to enlarge distant people. It can improve recall in wide CCTV scenes, at the cost of slower analysis. The default person confidence threshold is higher to reduce false positives; lower it if the clip is difficult, understanding this can also admit false detections. Blurred, obscured, extremely small, or unusual-angle people can still be missed. The displayed people count is an approximate count of short-lived tracks, not a verified identity count. Review detections before acting on them. Model and implementation attribution: [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox), Apache-2.0.

The uploaded file is written to a temporary file for OpenCV and deleted at the end of the run. In a cloud deployment, the file is processed by that hosting service, so use only footage you are allowed to upload. Precision, recall, F1, false alarms, and missed events are intentionally omitted until labeled ground-truth data is available. The UI does not claim those metrics without a matching evaluation dataset.

## Scope

Incident history is session-only, and evidence is an annotated still frame rather than an exported video. This starter app does not include persistence, authentication, or a trained surveillance model.
