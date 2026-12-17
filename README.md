# Sentinel-Z

Sentinel-Z is a Streamlit video-analysis app for reviewing person detections and events produced by configured security rules. It uses OpenCV DNN with the YOLOX-S COCO model, keeps person-class detections, and can draw annotated frames and restricted-zone overlays. It analyzes uploaded clips; it is not a live-camera monitoring service.

## Run locally

Use Python 3.10 or newer. The drawable-canvas dependency and current Streamlit components require Python 3.10+ and Streamlit 1.53+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload an MP4, MOV, AVI, or MKV on **Overview** or **Analyze**. On the analysis page, draw one restricted-zone rectangle on the first frame; it locks after selection and can be redrawn with **Reset zone**. Motion inside the selected zone triggers a person-model check, with periodic rescans to catch people who pause. Motion itself is never counted as a person. Rules can generate restricted-zone, restricted-hours, and extended-presence events.

## Interface

The app uses a light-first, restrained visual system, compact top navigation, session metrics, and a video-focused analysis workspace. Incidents can be searched and filtered, exported to CSV, reviewed, and downloaded as evidence images. Evaluation charts show measured run data; they do not claim precision or recall without labeled ground truth.

## Detection and limitations

The app downloads the YOLOX-S ONNX model from OpenCV Zoo on first analysis and caches it on the app host. Optional small-person scanning runs on overlapping crops to enlarge distant people, at the cost of processing time. The people total is an approximate track count; tracks may split or merge. Low-resolution, blurred, obstructed, or unusual-angle footage can produce missed detections or false positives. Review evidence before acting on alerts. Model attribution: [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox), Apache-2.0.

Uploaded clips are copied to a temporary file for OpenCV and removed after processing. In a hosted deployment, video is processed by that hosting service. Use only footage you are allowed to upload. Incident history and metrics are held in the Streamlit session and do not persist through a host restart. This project does not include authentication or a trained surveillance-specific model.

## Deployment

The app entry point is `app.py`. Install the packages in `requirements.txt`, then deploy the repository through the existing Streamlit hosting workflow. After pushing changes to the connected GitHub branch, wait for the host to finish rebuilding and open the app to verify the Overview and Analyze pages.
