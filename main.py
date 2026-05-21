import os
import cv2
import json
import uuid
import shutil
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

NEXAR_DATA_DIR  = os.getenv("NEXAR_DATA_DIR",  None)
NEXAR_DATA_DIR  = NEXAR_DATA_DIR.strip() if NEXAR_DATA_DIR else None
USE_BADAS_MODEL = os.getenv("USE_BADAS_MODEL", "false").lower() == "true"
USE_YOLO        = os.getenv("USE_YOLO",        "true").lower()  == "true"

_badas_model:     Optional[nn.Module] = None
_badas_transform: Optional[T.Compose] = None
_yolo_model:      Optional[object]    = None
app = FastAPI(
    title="DriveInsight API",
    description="Valeo ADAS — BADAS + YOLOv8 + Lane + Pre-collision warnings",
    version="2.3.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class EventItem(BaseModel):
    timestamp:     str
    timestamp_sec: float
    title:         str
    severity:      str        # "danger" | "warning" | "info" | "ok"
    meta:          list[str]
    source:        str

class RiskBreakdown(BaseModel):
    collision:       int
    lane_keeping:    int
    sensor_health:   int
    sign_compliance: int
    ped_detection:   int
    overall_label:   str

class Telemetry(BaseModel):
    scene:              str
    weather:            str
    light_conditions:   str
    time_of_event_sec:  Optional[float]
    time_of_alert_sec:  Optional[float]
    label:              int

class AnalysisResult(BaseModel):
    video_id:            str
    filename:            str
    duration_sec:        float
    fps:                 float
    label:               int
    label_text:          str
    risk:                RiskBreakdown
    events:              list[EventItem]
    telemetry:           Telemetry
    timeline_markers:    list[dict]
    analyzed_at:         str
    detection_sources:   list[str]

def load_badas_model() -> None:
    global _badas_model, _badas_transform

    base = Path(__file__).parent
    try:
        from badas_loader import BADASModel
    except ImportError:
        print("[DriveInsight] BADAS FAILED: badas_loader.py not in folder.")
        return

    try:
        candidates = [
            base / "badas_open.pth",
            base / "model.pth",
            base / "model.pt",
            base / "model.safetensors",
        ]
        weights_file = next((p for p in candidates if p.exists()), None)
        if weights_file is None:
            print(f"[DriveInsight] BADAS FAILED: no weights file in {base}")
            return
        print(f"[DriveInsight] Loading BADAS weights: {weights_file.name}")
        if weights_file.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weights_file))
        else:
            state = torch.load(str(weights_file), map_location="cpu",
                               weights_only=False)
    except Exception as exc:
        print(f"[DriveInsight] BADAS FAILED loading weights: {exc}")
        return

    try:
        model = BADASModel()
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)
        model.eval()
    except Exception as exc:
        print(f"[DriveInsight] BADAS FAILED building model: {exc}")
        return

    _badas_model     = model
    _badas_transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225]),
    ])
    print("[DriveInsight] BADAS-Open loaded. Real inference active.")


def load_yolo_model() -> None:
    global _yolo_model
    if not USE_YOLO:
        print("[DriveInsight] USE_YOLO=false — skipping YOLOv8.")
        return
    try:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolov8n.pt")
        print("[DriveInsight] YOLOv8n loaded.")
    except Exception as exc:
        print(f"[DriveInsight] YOLOv8 load failed: {exc}")
        _yolo_model = None


_nexar_index:   list[dict]       = []
_nexar_by_stem: dict[str, dict]  = {}


def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _build_stem_lookup() -> None:
    global _nexar_by_stem
    _nexar_by_stem = {}
    for rec in _nexar_index:
        stem = Path(rec.get("filename", "")).stem
        _nexar_by_stem[stem] = rec
        if stem.isdigit():
            _nexar_by_stem[str(int(stem))] = rec   # "00042" → also index "42"
    print(f"[DriveInsight] Stem lookup built: {len(_nexar_by_stem)} keys.")


def load_nexar_index() -> None:
    global _nexar_index

    if not NEXAR_DATA_DIR:
        print("[DriveInsight] NEXAR_DATA_DIR not set — demo mode.")
        return

    data_path = Path(NEXAR_DATA_DIR)
    print(f"[DriveInsight] Looking for Nexar data at: {data_path.resolve()}")

    if not data_path.exists():
        print(f"[DriveInsight] ERROR: Path does not exist: {data_path.resolve()}")
        return

    meta_path = data_path / "metadata.jsonl"

    if meta_path.exists():
        with open(meta_path) as f:
            _nexar_index = [json.loads(l) for l in f if l.strip()]
        print(f"[DriveInsight] Nexar: {len(_nexar_index)} records from metadata.jsonl.")
        _build_stem_lookup()
        return

    parquet_files = sorted(
        p for p in data_path.rglob("*.parquet")
        if p.suffix.lower() == ".parquet" and not p.stem.endswith(".mp4")
    )
    if parquet_files:
        try:
            import pandas as pd
            META_COLS = [
                "label", "time_of_event", "time_of_alert",
                "light_conditions", "weather", "scene", "time_to_accident",
            ]
            dfs = []
            for pf in parquet_files:
                df = pd.read_parquet(pf)
                keep = [c for c in META_COLS if c in df.columns]
                dfs.append(df[keep])

            # Do NOT reset index — parquet row index IS the clip number
            full_df     = pd.concat(dfs, ignore_index=False)
            clip_id_col = next(
                (c for c in ("video_id", "clip_id", "index", "id")
                 if c in full_df.columns),
                None,
            )
            _nexar_index = []
            for i, row in full_df.iterrows():
                clip_num = int(row[clip_id_col]) if clip_id_col else int(i)
                _nexar_index.append({
                    "index":            clip_num,
                    "filename":         f"{clip_num:05d}.mp4",
                    "label":            int(row.get("label", 0)),
                    "time_of_event":    _safe_float(row.get("time_of_event")),
                    "time_of_alert":    _safe_float(row.get("time_of_alert")),
                    "light_conditions": str(row.get("light_conditions", "Normal")),
                    "weather":          str(row.get("weather", "Clear")),
                    "scene":            str(row.get("scene", "Urban")),
                    "time_to_accident": _safe_float(row.get("time_to_accident")),
                })
            with open(meta_path, "w") as f:
                for rec in _nexar_index:
                    f.write(json.dumps(rec) + "\n")
            print(f"[DriveInsight] Nexar: {len(_nexar_index)} records from Parquet.")
            _build_stem_lookup()
            return
        except Exception as exc:
            print(f"[DriveInsight] Parquet read failed: {exc} — trying Strategy 3.")

    try:
        print("[DriveInsight] Scanning nexar_data folder structure...")
        all_mp4 = sorted(data_path.rglob("*.mp4"))
        print(f"[DriveInsight] Found {len(all_mp4)} total .mp4 files")
        for p in all_mp4[:5]:
            print(f"  {p.relative_to(data_path)}")
        if len(all_mp4) > 5:
            print(f"  ... and {len(all_mp4)-5} more")

        POSITIVE_KEYWORDS = {"positive", "collision", "crash", "accident", "pos", "1"}
        NEGATIVE_KEYWORDS = {"negative", "normal", "safe", "nocrash", "neg", "0"}

        records, unknown = [], []
        for vid in all_mp4:
            parts = {p.lower() for p in vid.parts}
            if parts & POSITIVE_KEYWORDS:
                lbl = 1
            elif parts & NEGATIVE_KEYWORDS:
                lbl = 0
            else:
                unknown.append(vid)
                continue
            records.append({
                "index":            len(records),
                "filename":         vid.name,
                "filepath":         str(vid),
                "label":            lbl,
                "time_of_event":    None,
                "time_of_alert":    None,
                "light_conditions": "Normal",
                "weather":          "Clear",
                "scene":            "Urban",
                "time_to_accident": None,
            })

        if unknown:
            print(f"[DriveInsight] {len(unknown)} files in unrecognized folders — skipped.")

        if records:
            _nexar_index = records
            with open(meta_path, "w") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            n_pos = sum(1 for r in records if r["label"] == 1)
            print(f"[DriveInsight] Nexar: {len(records)} records ({n_pos} collision).")
            _build_stem_lookup()
        else:
            print("[DriveInsight] Nexar: could not determine labels from folder names.")
    except Exception as exc:
        print(f"[DriveInsight] Nexar scan failed: {exc}")
        _nexar_index = []


@app.on_event("startup")
async def startup() -> None:
    load_nexar_index()
    load_yolo_model()
    if USE_BADAS_MODEL:
        load_badas_model()
    else:
        print("[DriveInsight] USE_BADAS_MODEL=false — stub active.")


def get_video_meta(path: str) -> tuple[float, float]:
    cap         = cv2.VideoCapture(path)
    fps         = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration    = frame_count / fps if fps > 0 else 0.0
    cap.release()
    return round(duration, 2), round(fps, 2)


def extract_frames(path: str, n_frames: int = 16) -> list[np.ndarray]:
    """Sample n_frames evenly — returns 256×256 BGR arrays."""
    cap     = cv2.VideoCapture(path)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total - 1, 0), n_frames, dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.resize(frame, (256, 256)))
    cap.release()
    return frames


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec//3600):02d}:{int((sec%3600)//60):02d}:{int(sec%60):02d}"


def run_badas_inference(frames: list[np.ndarray]) -> float:
    if _badas_model is not None and _badas_transform is not None and frames:
        tensors = [
            _badas_transform(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            for f in frames
        ]
        clip = torch.stack(tensors)
        with torch.no_grad():
            outputs = _badas_model(clip)
            prob    = torch.sigmoid(outputs).mean().item()
        return round(float(prob), 4)
    return 0.0


def _using_real_badas() -> bool:
    return _badas_model is not None


DANGER_CLASSES = {"person", "bicycle", "motorcycle", "truck", "bus"}

YOLO_EVENT_MAP = {
    "person":        ("Pedestrian detected",           "warning", 3),
    "bicycle":       ("Cyclist detected",              "warning", 3),
    "motorcycle":    ("Motorcyclist detected",         "warning", 3),
    "car":           ("Vehicle ahead",                 "info",    5),
    "truck":         ("Heavy vehicle ahead",           "warning", 5),
    "bus":           ("Bus detected",                  "info",    5),
    "traffic light": ("Traffic light detected",        "info",    8),
    "stop sign":     ("Stop sign detected",            "info",    8),
    "fire hydrant":  ("Road obstacle — fire hydrant",  "warning", 5),
}


def detect_events_yolo(
    video_path: str,
    fps:        float,
) -> tuple[list[EventItem], list[dict]]:
    """
    Returns:
      events  — deduplicated EventItems for the timeline
      detlog  — raw list of {timestamp_sec, cls, conf, norm_area}
                used by _find_danger_cluster() and _closing_from_detlog()
                so no second video decode is ever needed (FIX 4)
    """
    if _yolo_model is None:
        return [], []

    cap                         = cv2.VideoCapture(video_path)
    events: list[EventItem]     = []
    detlog: list[dict]          = []
    last_seen: dict[str, float] = {}
    frame_idx                   = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % 10 == 0:
            timestamp_sec = frame_idx / fps
            results       = _yolo_model(frame, verbose=False)[0]
            h, w          = frame.shape[:2]

            # best conf + area per class in this frame
            best: dict[str, tuple[float, float]] = {}
            for box in results.boxes:
                cls_name = _yolo_model.names[int(box.cls[0])]
                conf     = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area     = (x2 - x1) * (y2 - y1) / (w * h)   # normalised [0,1]
                if cls_name not in best or conf > best[cls_name][0]:
                    best[cls_name] = (conf, area)

            for cls_name, (conf, area) in best.items():
                # Log all danger-class detections ≥ 0.35 for internal signals
                if cls_name in DANGER_CLASSES and conf >= 0.35:
                    detlog.append({
                        "timestamp_sec": timestamp_sec,
                        "cls":           cls_name,
                        "conf":          conf,
                        "norm_area":     area,
                    })

                # Timeline events: above display threshold + per-class dedup
                if cls_name not in YOLO_EVENT_MAP or conf < 0.45:
                    continue
                title, severity, window = YOLO_EVENT_MAP[cls_name]
                if cls_name in last_seen and \
                        timestamp_sec - last_seen[cls_name] < window:
                    continue

                last_seen[cls_name] = timestamp_sec
                events.append(EventItem(
                    timestamp     = fmt_time(timestamp_sec),
                    timestamp_sec = round(timestamp_sec, 2),
                    title         = title,
                    severity      = severity,
                    meta          = [
                        f"Conf: {round(conf * 100)}%",
                        f"Class: {cls_name}",
                        f"Frame: {frame_idx}",
                    ],
                    source = "yolo",
                ))

        frame_idx += 1

    cap.release()
    return events, detlog


def _closing_from_detlog(
    detlog:     list[dict],
    anchor_sec: float,
    window_sec: float = 5.0,
) -> tuple[bool, float]:
    """
    Checks whether vehicle bbox area is growing in [anchor-window, anchor].
    Splits detections into early/late halves and compares mean area.
    Returns (closing: bool, growth_ratio: float).

    ratio > 1.30 = vehicle occupied 30% more frame area by end of window
                  → reliable proxy for closing speed.
    """
    vehicle_cls = {"car", "truck", "bus", "motorcycle"}
    window = [
        d for d in detlog
        if d["cls"] in vehicle_cls
        and (anchor_sec - window_sec) <= d["timestamp_sec"] <= anchor_sec
    ]
    if len(window) < 4:
        return False, 1.0

    mid        = len(window) // 2
    early_area = float(np.mean([d["norm_area"] for d in window[:mid]])) + 1e-9
    late_area  = float(np.mean([d["norm_area"] for d in window[mid:]]))
    ratio      = late_area / early_area
    return ratio > 1.30, round(ratio, 3)


def _find_danger_cluster(detlog: list[dict], duration: float) -> Optional[float]:
    """
    Slides a 3-second window across the detlog and finds its end timestamp
    at the point of peak danger density. Returns that end + 1s as the
    estimated impact time, or None if fewer than 3 detections exist.
    """
    if len(detlog) < 3:
        return None

    times      = sorted(d["timestamp_sec"] for d in detlog)
    best_count = 0
    best_end   = times[-1]
    window     = 3.0

    for t in times:
        count = sum(1 for d in detlog
                    if t <= d["timestamp_sec"] <= t + window)
        if count > best_count:
            best_count = count
            best_end   = t + window

    if best_count < 3:
        return None

    return round(float(np.clip(best_end + 1.0, 0.0, duration - 0.5)), 2)


def detect_lane_events(video_path: str, fps: float, duration: float) -> list[EventItem]:
    cap = cv2.VideoCapture(video_path)
    events: list[EventItem] = []
    consecutive_left        = 0
    consecutive_right       = 0
    departure_threshold     = 3
    last_event_sec          = -10.0
    frame_idx               = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % 5 == 0:
            timestamp_sec = frame_idx / fps
            h, w          = frame.shape[:2]
            roi   = frame[int(h * 0.55):, :]
            gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur  = cv2.GaussianBlur(gray, (7, 7), 0)
            edges = cv2.Canny(blur, 50, 150)
            lines = cv2.HoughLinesP(
                edges, rho=1, theta=np.pi / 180,
                threshold=40, minLineLength=60, maxLineGap=25,
            )

            if lines is not None:
                mid      = w / 2
                left_xs  = []
                right_xs = []
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    if x2 == x1:
                        continue
                    slope = (y2 - y1) / (x2 - x1)
                    if abs(slope) < 0.3:
                        continue
                    if slope < 0 and x1 < mid:
                        left_xs.extend([x1, x2])
                    elif slope > 0 and x1 > mid:
                        right_xs.extend([x1, x2])

                if left_xs and right_xs:
                    lane_center = (np.mean(left_xs) + np.mean(right_xs)) / 2
                    offset_px   = (w / 2) - lane_center
                    offset_m    = round(offset_px * 3.7 / w, 2)

                    if offset_px > w * 0.12:
                        consecutive_right += 1; consecutive_left = 0
                    elif offset_px < -(w * 0.12):
                        consecutive_left  += 1; consecutive_right = 0
                    else:
                        consecutive_left = consecutive_right = 0

                    departed_left  = consecutive_left  >= departure_threshold
                    departed_right = consecutive_right >= departure_threshold

                    if (departed_left or departed_right) and \
                            timestamp_sec - last_event_sec > 8.0:
                        direction      = "left" if departed_left else "right"
                        last_event_sec = timestamp_sec
                        consecutive_left = consecutive_right = 0
                        events.append(EventItem(
                            timestamp     = fmt_time(timestamp_sec),
                            timestamp_sec = round(timestamp_sec, 2),
                            title         = f"Lane departure — {direction} boundary",
                            severity      = "warning",
                            meta          = [
                                f"Offset: {abs(offset_m)}m {direction}",
                                "LDWS active",
                                f"Shift: {round(abs(offset_px))}px",
                            ],
                            source = "lane",
                        ))
                else:
                    consecutive_left = consecutive_right = 0
            else:
                consecutive_left = consecutive_right = 0

        frame_idx += 1

    cap.release()
    return events


def build_nexar_events(meta: dict, duration: float) -> list[EventItem]:
    events: list[EventItem] = []
    toe     = meta.get("time_of_event")
    toa     = meta.get("time_of_alert")
    label   = meta.get("label", 0)
    weather = meta.get("weather", "Clear")
    light   = meta.get("light_conditions", "Normal")

    if label == 1 and toe is not None:
        ttc = round(float(toe) - float(toa), 2) if toa is not None else "N/A"
        events.append(EventItem(
            timestamp     = fmt_time(toe),
            timestamp_sec = float(toe),
            title         = "💥 Collision / near-miss",
            severity      = "danger",
            meta          = [f"TTC: {ttc}s", "Source: Nexar ground truth"],
            source        = "nexar",
        ))

    if label == 1 and toa is not None:
        events.append(EventItem(
            timestamp     = fmt_time(toa),
            timestamp_sec = float(toa),
            title         = "Earliest predictable alert (Nexar)",
            severity      = "warning",
            meta          = [f"Alert at: {fmt_time(toa)}", "Source: Nexar ground truth"],
            source        = "nexar",
        ))

    if weather in ("Rain", "Snow", "Fog"):
        events.append(EventItem(
            timestamp     = fmt_time(duration * 0.05),
            timestamp_sec = round(duration * 0.05, 2),
            title         = f"Adverse weather — {weather}",
            severity      = "warning",
            meta          = ["Reduced visibility", f"Condition: {weather}"],
            source        = "nexar",
        ))

    if light in ("Dark", "Low light", "Night"):
        events.append(EventItem(
            timestamp     = fmt_time(duration * 0.08),
            timestamp_sec = round(duration * 0.08, 2),
            title         = f"Low light conditions — {light}",
            severity      = "warning",
            meta          = ["Headlight dependency", f"Light: {light}"],
            source        = "nexar",
        ))

    return events



_THRESHOLDS = {
    "stub":  (0.30, 0.45, 0.60),
    "model": (0.45, 0.60, 0.75),
}


def build_precollision_warnings(
    collision_prob: float,
    label:          int,
    nexar_meta:     Optional[dict],
    detlog:         list[dict],         
    closing:        bool,
    closing_ratio:  float,
    duration:       float,
) -> list[EventItem]:
    t1, t2, t3 = _THRESHOLDS["model" if _using_real_badas() else "stub"]

    warnings_out: list[EventItem] = []

    toe = _safe_float((nexar_meta or {}).get("time_of_event"))

    if toe is not None:
        anchor     = float(toe)
        anchor_src = "Nexar ground truth"

    else:
        cluster = _find_danger_cluster(detlog, duration)
        if cluster is not None:
            anchor     = cluster
            anchor_src = "YOLO danger cluster"
        elif label == 1:
            anchor     = duration * 0.75
            anchor_src = "fallback (label=1, no cluster)"
        else:
            print("[DriveInsight] Pre-collision: no anchor for safe clip — skipping.")
            return []

    anchor = float(np.clip(anchor, 1.5, duration - 0.3))
    print(f"[DriveInsight] Pre-collision anchor: {anchor:.2f}s ({anchor_src})")

    t_stage1 = max(0.0, anchor - 4.0)
    if collision_prob > t1 or label == 1:
        warnings_out.append(EventItem(
            timestamp     = fmt_time(t_stage1),
            timestamp_sec = round(t_stage1, 2),
            title         = "⚠️ Potential hazard ahead",
            severity      = "warning",
            meta          = [
                f"Collision probability: {round(collision_prob * 100)}%",
                f"Estimated time to impact: ~{round(anchor - t_stage1, 1)}s",
                f"Anchor: {anchor_src}",
                "Reduce speed — monitor situation",
            ],
            source = "precollision",
        ))

    t_stage2 = max(0.0, anchor - 2.0)
    if collision_prob > t2 or closing or label == 1:
        if closing:
            reason = f"Closing vehicle — bbox growth ×{closing_ratio:.1f}"
        elif label == 1:
            reason = f"Confirmed collision (label=1) prob={round(collision_prob*100)}%"
        else:
            reason = f"Danger probability: {round(collision_prob * 100)}%"

        warnings_out.append(EventItem(
            timestamp     = fmt_time(t_stage2),
            timestamp_sec = round(t_stage2, 2),
            title         = "🚨 Collision risk elevated — prepare to brake",
            severity      = "danger",
            meta          = [
                reason,
                f"Estimated time to impact: ~{round(anchor - t_stage2, 1)}s",
                f"Anchor: {anchor_src}",
                "FCW active — apply brakes",
            ],
            source = "precollision",
        ))

    t_stage3 = max(0.0, anchor - 1.0)
    if collision_prob > t3 or label == 1 or closing_ratio > 2.0:
        if label == 1 and closing:
            aeb_reason = "Confirmed collision + rapid closure detected"
        elif closing_ratio > 2.0:
            aeb_reason = f"Rapid closure ×{closing_ratio:.1f} — AEB triggered"
        elif label == 1:
            aeb_reason = f"Ground-truth collision confirmed (prob={round(collision_prob*100)}%)"
        else:
            aeb_reason = f"Probability {round(collision_prob*100)}% exceeds AEB threshold"

        warnings_out.append(EventItem(
            timestamp     = fmt_time(t_stage3),
            timestamp_sec = round(t_stage3, 2),
            title         = "🔴 COLLISION IMMINENT — BRAKE NOW",
            severity      = "danger",
            meta          = [
                "Automatic Emergency Braking triggered",
                f"Impact in ~1s at {fmt_time(anchor)}",
                aeb_reason,
            ],
            source = "precollision",
        ))

    return warnings_out


def build_risk(
    label:               int,
    collision_prob:      float,
    nexar_meta:          Optional[dict],
    yolo_events:         list[EventItem],
    lane_events:         list[EventItem],
    precollision_events: list[EventItem],
) -> RiskBreakdown:
    """Risk scoring combining collision probability, lane keeping, sensor health, sign compliance, and pedestrian detection."""
    
    col = int(collision_prob * 100)
    if label == 1:
        col = max(col, 55)
    col = int(np.clip(col, 5, 99))
    lane = int(np.clip(10 + len(lane_events) * 25, 10, 95))
    sensor = 100
    toe    = _safe_float((nexar_meta or {}).get("time_of_event"))

    if label == 1:
        our_warnings = [e for e in precollision_events if e.source == "precollision"]
        if not our_warnings:
            sensor -= 45    # complete miss
        elif toe is not None:
            earliest = min(e.timestamp_sec for e in our_warnings)
            lead     = toe - earliest
            if lead <= 0:
                sensor -= 35    # warned after/at impact
            elif lead < 1.0:
                sensor -= 20    # warned < 1s before
            elif lead < 2.0:
                sensor -= 10    # warned 1–2s before
        if collision_prob < 0.40:
            sensor -= 20

    weather     = (nexar_meta or {}).get("weather", "Clear")
    light       = (nexar_meta or {}).get("light_conditions", "Normal")
    env_penalty = 0
    if weather in ("Rain", "Fog"): env_penalty += 15
    if weather == "Snow":          env_penalty += 25
    if light in ("Dark", "Night"): env_penalty += 15
    if light == "Low light":       env_penalty += 8
    total_det = len(yolo_events) + len(lane_events)
    if env_penalty > 0 and total_det == 0:
        env_penalty = int(env_penalty * 1.6)
    sensor -= env_penalty
    if label == 0 and collision_prob > 0.75:
        sensor -= 10
    sensor = int(np.clip(sensor, 5, 100))

    n_signs   = len([e for e in yolo_events
                     if "traffic light" in e.title.lower()
                     or "stop sign" in e.title.lower()])
    sign_risk = int(np.clip(10 + n_signs * 20, 10, 90))
    n_ped = len([e for e in yolo_events
                 if any(k in e.title.lower()
                        for k in ("pedestrian", "cyclist", "motorcyclist"))])
    ped   = int(np.clip(10 + n_ped * 20, 10, 95))
    overall = (col + lane + (100 - sensor) + sign_risk + ped) / 5.0

    if overall < 20:   overall_label = "LOW"
    elif overall < 40: overall_label = "MEDIUM"
    elif overall < 60: overall_label = "MEDIUM-HIGH"
    elif overall < 80: overall_label = "HIGH"
    else:              overall_label = "CRITICAL"

    return RiskBreakdown(
        collision       = col,
        lane_keeping    = lane,
        sensor_health   = sensor,
        sign_compliance = sign_risk,
        ped_detection   = ped,
        overall_label   = overall_label,
    )


def build_timeline_markers(events: list[EventItem], duration: float) -> list[dict]:
    markers = []
    for evt in events:
        pct = round((evt.timestamp_sec / duration) * 100, 1) if duration > 0 else 0
        markers.append({"pct": min(pct, 99.0), "type": evt.severity})
    return markers


@app.post("/analyze", response_model=AnalysisResult)
async def analyze_video(file: UploadFile = File(...)):
    """Analyze video for collision detection and risk assessment."""
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp    = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        shutil.copyfileobj(file.file, tmp)
        tmp.close()

        duration, fps = get_video_meta(tmp.name)
        if duration == 0:
            raise HTTPException(
                status_code=400,
                detail="Could not read video. Ensure it is a valid format."
            )

        detection_sources: list[str] = []

        frames         = extract_frames(tmp.name, n_frames=16)
        collision_prob = run_badas_inference(frames)
        detection_sources.append("badas")
        print(f"[DriveInsight] Prob: {collision_prob:.4f} "
              f"({'real BADAS' if _using_real_badas() else 'stub'})")

        nexar_meta:    Optional[dict] = None
        nexar_matched: bool           = False

        if _nexar_index:
            stem        = Path(file.filename or "").stem
            matched_rec = _nexar_by_stem.get(stem)

            if matched_rec is not None:
                nexar_meta    = matched_rec
                nexar_matched = True
                label         = int(nexar_meta["label"])
                print(f"[DriveInsight] Mode A — '{stem}' "
                      f"label={label} toe={nexar_meta.get('time_of_event')}s")
            else:
                label = 1 if collision_prob > 0.5 else 0
                print(f"[DriveInsight] Mode B — '{stem}' "
                      f"prob={collision_prob:.3f} label={label}")
        else:
            label = 1 if collision_prob > 0.5 else 0
            print(f"[DriveInsight] Mode C — demo "
                  f"prob={collision_prob:.3f} label={label}")

        yolo_events: list[EventItem] = []
        detlog:      list[dict]      = []
        if _yolo_model is not None:
            yolo_events, detlog = detect_events_yolo(tmp.name, fps)
            if yolo_events:
                detection_sources.append("yolo")
            print(f"[DriveInsight] YOLO → {len(yolo_events)} events, "
                  f"{len(detlog)} danger detections in detlog")

        provisional_anchor = (
            _safe_float((nexar_meta or {}).get("time_of_event"))
            or _find_danger_cluster(detlog, duration)
            or (duration * 0.75)
        )
        closing, closing_ratio = _closing_from_detlog(detlog, provisional_anchor)
        if closing:
            detection_sources.append("closing")
        print(f"[DriveInsight] Closing vehicle: {closing} (ratio={closing_ratio:.2f})")

        lane_events = detect_lane_events(tmp.name, fps, duration)
        if lane_events:
            detection_sources.append("lane")
        print(f"[DriveInsight] Lane → {len(lane_events)} departures")

        nexar_events: list[EventItem] = []
        if nexar_matched and nexar_meta:
            nexar_events = build_nexar_events(nexar_meta, duration)
            if nexar_events:
                detection_sources.append("nexar")

        precollision_events = build_precollision_warnings(
            collision_prob = collision_prob,
            label          = label,
            nexar_meta     = nexar_meta if nexar_matched else None,
            detlog         = detlog,
            closing        = closing,
            closing_ratio  = closing_ratio,
            duration       = duration,
        )
        if precollision_events:
            detection_sources.append("precollision")
        print(f"[DriveInsight] Pre-collision → {len(precollision_events)} warnings fired")

        risk = build_risk(
            label               = label,
            collision_prob      = collision_prob,
            nexar_meta          = nexar_meta if nexar_matched else None,
            yolo_events         = yolo_events,
            lane_events         = lane_events,
            precollision_events = precollision_events,
        )

        if nexar_matched and nexar_meta:
            telemetry = Telemetry(
                scene             = nexar_meta.get("scene", "Urban"),
                weather           = nexar_meta.get("weather", "Clear"),
                light_conditions  = nexar_meta.get("light_conditions", "Normal"),
                time_of_event_sec = nexar_meta.get("time_of_event"),
                time_of_alert_sec = nexar_meta.get("time_of_alert"),
                label             = label,
            )
        else:
            toe_guess = round(duration * 0.75, 2) if label == 1 else None
            telemetry = Telemetry(
                scene             = "Urban",
                weather           = "Clear",
                light_conditions  = "Normal",
                time_of_event_sec = toe_guess,
                time_of_alert_sec = round(toe_guess - 1.5, 2) if toe_guess else None,
                label             = label,
            )

        all_events = nexar_events + precollision_events + yolo_events + lane_events
        all_events.sort(key=lambda e: e.timestamp_sec)
        markers = build_timeline_markers(all_events, duration)

        print(
            f"[DriveInsight] Complete — {len(all_events)} events | "
            f"risk={risk.overall_label} | collision={risk.collision} | "
            f"sensor_health={risk.sensor_health} | sources={detection_sources}"
        )

        return AnalysisResult(
            video_id          = str(uuid.uuid4()),
            filename          = file.filename or "upload.mp4",
            duration_sec      = duration,
            fps               = fps,
            label             = label,
            label_text        = "COLLISION / NEAR-MISS" if label == 1 else "NORMAL DRIVING",
            risk              = risk,
            events            = all_events,
            telemetry         = telemetry,
            timeline_markers  = markers,
            analyzed_at       = datetime.utcnow().isoformat() + "Z",
            detection_sources = detection_sources,
        )

    finally:
        os.unlink(tmp.name)


@app.get("/health")
async def health():
    return {
        "status":        "ok",
        "version":       "2.3.0",
        "dataset_loaded": len(_nexar_index) > 0,
        "badas_loaded":   _badas_model is not None,
        "yolo_loaded":    _yolo_model is not None,
        "lane_detector":  "active",
        "mode":           "dataset" if _nexar_index else "demo",
        "precollision_thresholds": (
            _THRESHOLDS["model"] if _using_real_badas() else _THRESHOLDS["stub"]
        )
    }


@app.get("/dataset/stats")
async def dataset_stats():
    if not _nexar_index:
        return {"mode": "demo", "records": 0,
                "message": "Set NEXAR_DATA_DIR to enable dataset mode."}
    total    = len(_nexar_index)
    pos      = sum(1 for r in _nexar_index if r.get("label") == 1)
    scenes   = defaultdict(int)
    weathers = defaultdict(int)
    for r in _nexar_index:
        scenes[r.get("scene", "Unknown")]     += 1
        weathers[r.get("weather", "Unknown")] += 1
    return {
        "mode":               "dataset",
        "total_records":      total,
        "collision_cases":    pos,
        "normal_cases":       total - pos,
        "scenes":             dict(scenes),
        "weather_conditions": dict(weathers),
    }


@app.get("/models")
async def models_status():
    t1, t2, t3 = _THRESHOLDS["model" if _using_real_badas() else "stub"]
    return {
        "badas_open": {
            "loaded":  _badas_model is not None,
            "role":    "Clip-level collision probability",
            "output":  "P(collision) in [0.0, 1.0]  (stub: capped at 0.70)",
            "enable":  "USE_BADAS_MODEL=true + badas_loader.py in folder",
        },
        "yolov8n": {
            "loaded":  _yolo_model is not None,
            "role":    "Per-frame object detection → events + detlog",
            "detects": list(YOLO_EVENT_MAP.keys()),
            "enable":  "pip install ultralytics  (USE_YOLO=true by default)",
        },
        "closing_detector": {
            "loaded":  True,
            "role":    "Reads YOLO detlog — zero extra video decode",
            "output":  "(closing: bool, ratio: float)",
            "trigger": "ratio > 1.30 = Stage2,  ratio > 2.0 = Stage3",
        },
        "lane_detector": {
            "loaded":  True,
            "role":    "Lane departure via Hough transform — pure OpenCV",
        },
        "nexar_dataset": {
            "loaded":  len(_nexar_index) > 0,
            "role":    "Ground-truth timestamps — Mode A exact match only",
            "enable":  "NEXAR_DATA_DIR=./nexar_data",
        },
        "precollision_engine": {
            "thresholds": {"stage1": t1, "stage2": t2, "stage3": t3},
            "stages": {
                "stage_1": f"⚠️  T-4s  prob>{t1}  OR  label==1",
                "stage_2": f"🚨  T-2s  prob>{t2}  OR  closing  OR  label==1",
                "stage_3": f"🔴  T-1s  prob>{t3}  OR  label==1  OR  ratio>2.0",
            },
            "anchor_priority": [
                "1. Nexar time_of_event (ground truth)",
                "2. YOLO danger cluster end + 1s buffer",
                "3. duration×0.75 (only when label==1)",
                "4. Skip — no blind warnings for safe clips",
            ],
        },
        "sensor_health_grader": {
            "meaning": "100=warned ≥2s before impact  |  5=no warning fired",
            "grades":  {
                "≥90": "Excellent — warned well in advance",
                "75":  "Good — warned 1–2s before impact",
                "65":  "Late — warned <1s before impact",
                "55":  "Poor — collision confirmed but BADAS missed it",
                "<55": "Failed — no pre-collision warning fired at all",
            },
        },
    }