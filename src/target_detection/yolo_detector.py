"""
YOLO-OBB detection using ONNX Runtime with QNN (NPU).
"""

import importlib.util
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import (
    YOLO_CONFIDENCE,
    YOLO_IOU_THRESHOLD,
    YOLO_ONNX_PATH,
    YOLO_SLICE_OVERLAP,
    YOLO_SLICE_SIZE,
)

_yolo_session = None

def is_yolo_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None

def load_yolo_model(model_path: Optional[str] = None):
    global _yolo_session
    
    if _yolo_session is not None:
        return _yolo_session
    
    import onnxruntime as ort
    
    model_path = model_path or str(YOLO_ONNX_PATH)
    path_obj = Path(model_path)
    
    if not path_obj.exists():
        print(f"Warning: Model not found at {model_path}")
        return None
    
    print(f"[YOLO] Loading {path_obj.name}")
    t0 = time.time()
    
    # Use QNN (NPU) only
    _yolo_session = ort.InferenceSession(
        str(path_obj), 
        providers=['QNNExecutionProvider', 'CPUExecutionProvider']
    )
    
    print(f"[YOLO] Loaded in {time.time() - t0:.2f}s")
    print(f"[YOLO] Providers: {_yolo_session.get_providers()}")
    
    inp = _yolo_session.get_inputs()[0]
    out = _yolo_session.get_outputs()[0]
    print(f"[YOLO] Input: {inp.name} {inp.shape}, Output: {out.name} {out.shape}")
    
    return _yolo_session

def get_slices(image_shape, slice_size, overlap_ratio):
    height, width = image_shape[:2]
    step = int(slice_size * (1 - overlap_ratio))
    slices = []
    y = 0
    while y < height:
        x = 0
        while x < width:
            x_start, y_start = x, y
            if x_start + slice_size > width:
                x_start = max(0, width - slice_size)
            if y_start + slice_size > height:
                y_start = max(0, height - slice_size)
            slices.append((x_start, y_start, slice_size, slice_size))
            if x_start + slice_size >= width:
                break
            x += step
        if y_start + slice_size >= height:
            break
        y += step
    return list(set(slices))

def preprocess_image(img, input_size):
    if img.shape[0] != input_size or img.shape[1] != input_size:
        img = cv2.resize(img, (input_size, input_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)[np.newaxis, ...]

def compute_corners(cx, cy, w, h, angle):
    c, s = math.cos(angle), math.sin(angle)
    hw, hh = w / 2, h / 2
    corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    R = np.array([[c, -s], [s, c]])
    return (R @ corners.T).T + [cx, cy]

def run_sliced_inference(
    frame: np.ndarray,
    model=None,
    slice_size: int = YOLO_SLICE_SIZE,
    overlap: float = YOLO_SLICE_OVERLAP,
    conf_threshold: float = YOLO_CONFIDENCE,
    iou_threshold: float = YOLO_IOU_THRESHOLD,
    verbose: bool = False
) -> List[Dict]:
    """Run YOLO inference by resizing frame to model input size."""
    _ = overlap, verbose
    if model is None:
        model = load_yolo_model()
    if model is None:
        return []

    input_name = model.get_inputs()[0].name
    h_orig, w_orig = frame.shape[:2]
    
    # Resize full frame to model input size (maintains correct target scale)
    blob = preprocess_image(frame, slice_size)
    
    print(
        f"  [YOLO] Running inference on resized frame ({w_orig}x{h_orig} -> "
        f"{slice_size}x{slice_size})...",
        flush=True,
    )
    
    outputs = model.run(None, {input_name: blob})
    raw = outputs[0][0]
    
    if raw.shape[0] < raw.shape[1]:
        raw = raw.T
    
    # Format: cx, cy, w, h, confidence, angle
    scores = raw[:, 4]  # Col 4 is confidence (already 0-1)
    
    # Scale factors to map back to original frame coords
    scale_x = w_orig / slice_size
    scale_y = h_orig / slice_size
    
    all_detections = []
    for j in np.where(scores > conf_threshold)[0]:
        cx, cy, w, h = raw[j, :4]
        conf = scores[j]
        angle = raw[j, 5]  # Col 5 is angle in radians
        
        # Scale coords back to original frame
        cx_orig = cx * scale_x
        cy_orig = cy * scale_y
        w_orig_scaled = w * scale_x
        h_orig_scaled = h * scale_y
        
        corners = compute_corners(cx_orig, cy_orig, w_orig_scaled, h_orig_scaled, angle)
        corners_list = [(float(p[0]), float(p[1])) for p in corners]
        
        xs = [c[0] for c in corners_list]
        ys = [c[1] for c in corners_list]
        
        all_detections.append({
            'bbox': (min(xs), min(ys), max(xs), max(ys)),
            'obb': {
                'cx': float(cx_orig),
                'cy': float(cy_orig),
                'w': float(w_orig_scaled),
                'h': float(h_orig_scaled),
                'angle': float(angle),
                'corners': corners_list
            },
            'confidence': float(conf),
            'class_id': 0,
        })

    final = apply_nms(all_detections, iou_threshold)
    print(f"  [YOLO] Found {len(all_detections)} raw -> {len(final)} NMS", flush=True)
    return final

def apply_nms(detections, iou_threshold=0.5):
    if not detections:
        return []
    boxes = [[d['bbox'][0], d['bbox'][1], d['bbox'][2]-d['bbox'][0], d['bbox'][3]-d['bbox'][1]] for d in detections]
    scores = [d['confidence'] for d in detections]
    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, iou_threshold)
    if indices is None or len(indices) == 0:
        return []
    if isinstance(indices, np.ndarray):
        indices = indices.flatten()
    return [detections[i] for i in indices]

def draw_yolo_detections(frame, detections, color=(0, 255, 255), thickness=2):
    display = frame.copy()
    for det in detections:
        obb = det.get('obb')
        if obb and 'corners' in obb:
            box = np.array([[int(c[0]), int(c[1])] for c in obb['corners']], dtype=np.int32)
            cv2.polylines(display, [box], True, color, thickness)
            cv2.circle(display, (int(obb['cx']), int(obb['cy'])), 5, (255, 0, 255), -1)
    return display
