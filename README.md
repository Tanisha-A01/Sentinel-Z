# Sentinel-Z

A Streamlit video analysis MVP. It uses OpenCV DNN with the lightweight NanoDet model trained on COCO, draws person and restricted-zone overlays, and records events when a detection intersects configured rules. When run locally, processing happens on your computer; when deployed to Streamlit Community Cloud, uploaded clips are processed by the hosted app.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload an MP4, MOV, AVI, or MKV on **Overview** or **Live Analysis**. Draw the restricted zone directly on the video frame with the rectangle canvas. Rules flag restricted-zone entry, optional restricted-hours presence, and a person remaining in view beyond the configured duration. The frame limit bounds processing time. Metrics and evidence are held in the current Streamlit session; they are cleared when the app restarts.

## Detection and evaluation notes

The app downloads the NanoDet ONNX model from OpenCV Zoo on the first analysis; the model is about 4 MB and is cached on the app host. The optional small-person detail scan runs the full frame and four overlapping crops to make distant people larger for detection. It can improve recall in wide CCTV scenes, at the cost of slower analysis. Blurred, obscured, extremely small, or unusual-angle people can still be missed; no detector can guarantee recognition in every poor-quality video. The tracker uses nearby box centers as approximate IDs; those IDs are not reliable identities. Review detections before acting on them. Model and implementation attribution: [OpenCV Zoo NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet), Apache-2.0.

The uploaded file is written to a temporary file for OpenCV and deleted at the end of the run. In a cloud deployment, the file is processed by that hosting service, so use only footage you are allowed to upload. Precision, recall, F1, false alarms, and missed events are intentionally omitted until labeled ground-truth data is available. The UI does not claim those metrics without a matching evaluation dataset.

## Scope

Incident history is session-only, and evidence is an annotated still frame rather than an exported video. This starter app does not include persistence, authentication, or a trained surveillance model.
