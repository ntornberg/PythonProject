"""
YOLO-OBB detection with oriented bounding boxes.

Uses ONNX Runtime with QNN/DirectML for NPU/GPU acceleration.
Custom YOLO-OBB model outputs rotated boxes (cx, cy, w, h, angle).
"""

import cv2
import numpy as np
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Line profiler decorator (no-op if not profiling)
try:
    profile
except NameError:
    def profile(func): return func

from .config import (
    YOLO_ONNX_PATH, YOLO_SLICE_SIZE, YOLO_SLICE_OVERLAP,
    YOLO_CONFIDENCE, YOLO_IOU_THRESHOLD
)


# Global model cache
_onnx_session = None
_onnx_available = None


def is_yolo_available() -> bool:
    """Check if ONNX Runtime with hardware acceleration is available."""
    global _onnx_available
    if _onnx_available is None:
        try:
            import onnxruntime as ort
            # Check available providers - prioritize NPU > GPU > CPU
            providers = ort.get_available_providers()
            
            if 'QNNExecutionProvider' in providers:
                _onnx_available = True
                print(f"[YOLO] QNN (NPU) available!")
            elif 'DmlExecutionProvider' in providers:
                _onnx_available = True
                print(f"[YOLO] DirectML (GPU) available")
            elif 'CPUExecutionProvider' in providers:
                _onnx_available = True
                print(f"[YOLO] Only CPU available (slower)")
            else:
                print(f"[YOLO] No suitable providers. Available: {providers}")
                _onnx_available = False
        except ImportError:
            print("Warning: onnxruntime not installed. YOLO detection disabled.")
            _onnx_available = False
    return _onnx_available


@profile
def load_yolo_model(model_path: Optional[str] = None) -> Optional[object]:
    """Load the YOLO-Pose ONNX model with best available hardware acceleration.
    
    Priority: QNN (NPU) > DirectML (GPU) > CPU
    
    Args:
        model_path: Path to ONNX model. Uses config default if None.
        
    Returns:
        ONNX InferenceSession or None if unavailable.
    """
    global _onnx_session
    
    if not is_yolo_available():
        return None
    
    if _onnx_session is not None:
        print("[YOLO] Using cached ONNX session")
        return _onnx_session
    
    model_path = model_path or str(YOLO_ONNX_PATH)
    
    if not Path(model_path).exists():
        print(f"Warning: ONNX model not found at {model_path}")
        return None
    
    print(f"[YOLO] Loading ONNX model from {model_path}...")
    t0 = time.time()
    
    import onnxruntime as ort
    
    # Try providers in priority order: NPU > GPU > CPU
    providers = ort.get_available_providers()
    
    if 'QNNExecutionProvider' in providers:
        # Qualcomm Hexagon NPU
        session_providers = ['QNNExecutionProvider', 'CPUExecutionProvider']
        provider_name = "QNN (Hexagon NPU)"
    elif 'DmlExecutionProvider' in providers:
        # DirectML (Qualcomm/AMD/Intel GPU)
        session_providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
        provider_name = "DirectML (GPU)"
    else:
        # CPU fallback
        session_providers = ['CPUExecutionProvider']
        provider_name = "CPU"
    
    print(f"[YOLO] Using {provider_name}")
    
    _onnx_session = ort.InferenceSession(model_path, providers=session_providers)
    
    print(f"[YOLO] Model loaded in {time.time() - t0:.2f}s")
    
    # Print input/output info
    inputs = _onnx_session.get_inputs()
    outputs = _onnx_session.get_outputs()
    print(f"[YOLO] Input: {inputs[0].name} {inputs[0].shape}")
    print(f"[YOLO] Outputs: {[o.name for o in outputs]}")
    
    return _onnx_session


@profile
def generate_slices(
    image_shape: Tuple[int, int],
    slice_size: int = YOLO_SLICE_SIZE,
    overlap: float = YOLO_SLICE_OVERLAP
) -> List[Tuple[int, int, int, int]]:
    """Generate slice coordinates for an image."""
    h, w = image_shape[:2]
    step = int(slice_size * (1 - overlap))
    
    slices = []
    
    y = 0
    while y < h:
        x = 0
        while x < w:
            x1 = x
            y1 = y
            x2 = min(x + slice_size, w)
            y2 = min(y + slice_size, h)
            
            # Adjust if slice would be too small at edge
            if x2 - x1 < slice_size // 2:
                x1 = max(0, w - slice_size)
                x2 = w
            if y2 - y1 < slice_size // 2:
                y1 = max(0, h - slice_size)
                y2 = h
                
            slices.append((x1, y1, x2, y2))
            
            x += step
            if x >= w:
                break
                
        y += step
        if y >= h:
            break
    
    # Remove duplicates
    slices = list(set(slices))
    
    return slices


@profile
def preprocess_image(image: np.ndarray, target_size: int = 640) -> Tuple[np.ndarray, float]:
    """Preprocess image for YOLO ONNX model.
    
    Args:
        image: BGR image (H, W, 3)
        target_size: Target size for model input
        
    Returns:
        Preprocessed tensor (1, 3, H, W) and scale factor
    """
    h, w = image.shape[:2]
    
    # Pad to square
    max_dim = max(h, w)
    scale = target_size / max_dim
    
    # Resize
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    
    # Pad to target_size x target_size
    padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w] = resized
    
    # Convert BGR to RGB, normalize to [0, 1], transpose to CHW
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    batch = np.expand_dims(chw, axis=0)
    
    return batch, scale


@profile
def postprocess_detections(
    outputs: List[np.ndarray],
    scale: float,
    conf_threshold: float = 0.25,
    slice_offset: Tuple[int, int] = (0, 0)
) -> List[Dict]:
    """Postprocess YOLO-OBB ONNX output.
    
    OBB output format: (1, num_detections, 6+nc) where:
    - 4 values: cx, cy, w, h (box center and dimensions)
    - 1 value: angle (rotation in radians)
    - 1 value: confidence score
    - nc values: class probabilities (optional, we use single class)
    """
    detections = []
    
    # Output shape: (1, 6, 8400) or similar - transpose to (8400, 6)
    output = outputs[0].squeeze()
    
    if output.shape[0] < output.shape[1]:
        output = output.T
    
    # For OBB: columns are [cx, cy, w, h, angle, conf] or [cx, cy, w, h, conf, angle]
    # Ultralytics OBB format: [cx, cy, w, h, conf, angle] (angle in radians)
    mask = output[:, 4] >= conf_threshold
    valid_dets = output[mask]
    if len(valid_dets) == 0:
        return []
    
    # Scale box parameters back to original image coordinates
    cx = valid_dets[:, 0] / scale + slice_offset[0]
    cy = valid_dets[:, 1] / scale + slice_offset[1]
    w  = valid_dets[:, 2] / scale
    h  = valid_dets[:, 3] / scale
    scores = valid_dets[:, 4]
    
    # Angle is in column 5 (radians, range typically -pi/2 to pi/2)
    angles = valid_dets[:, 5] if valid_dets.shape[1] > 5 else np.zeros(len(valid_dets))
    
    detections = []
    for i in range(len(valid_dets)):
        # Compute 4 corners of the rotated box
        corners = compute_obb_corners(cx[i], cy[i], w[i], h[i], angles[i])
        
        # Also compute axis-aligned bounding box for compatibility
        x_coords = [c[0] for c in corners]
        y_coords = [c[1] for c in corners]
        x1, x2 = min(x_coords), max(x_coords)
        y1, y2 = min(y_coords), max(y_coords)
        
        det = {
            'bbox': (float(x1), float(y1), float(x2), float(y2)),  # AABB for compatibility
            'obb': {
                'cx': float(cx[i]),
                'cy': float(cy[i]),
                'w': float(w[i]),
                'h': float(h[i]),
                'angle': float(angles[i]),
                'corners': corners  # List of 4 (x, y) tuples
            },
            'confidence': float(scores[i]),
            'class_id': 0,
        }
        detections.append(det)
    
    return detections


def compute_obb_corners(cx: float, cy: float, w: float, h: float, angle: float) -> List[Tuple[float, float]]:
    """Compute 4 corner points of an oriented bounding box.
    
    Args:
        cx, cy: Center coordinates
        w, h: Width and height
        angle: Rotation angle in radians
        
    Returns:
        List of 4 (x, y) corner coordinates, starting from top-left going clockwise
    """
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    
    # Half dimensions
    hw, hh = w / 2, h / 2
    
    # Corner offsets relative to center (before rotation)
    offsets = [
        (-hw, -hh),  # top-left
        ( hw, -hh),  # top-right
        ( hw,  hh),  # bottom-right
        (-hw,  hh),  # bottom-left
    ]
    
    corners = []
    for dx, dy in offsets:
        # Rotate and translate
        rx = cx + dx * cos_a - dy * sin_a
        ry = cy + dx * sin_a + dy * cos_a
        corners.append((float(rx), float(ry)))
    
    return corners


@profile
def run_sliced_inference(
    frame: np.ndarray,
    model: object = None,
    slice_size: int = YOLO_SLICE_SIZE,
    overlap: float = YOLO_SLICE_OVERLAP,
    conf_threshold: float = YOLO_CONFIDENCE,
    iou_threshold: float = YOLO_IOU_THRESHOLD,
    verbose: bool = False
) -> List[Dict]:
    """Run YOLO inference with image slicing using ONNX Runtime."""
    if model is None:
        model = load_yolo_model()
    
    if model is None:
        return []

    h, w = frame.shape[:2]
    
    t_start = time.time()
    
    all_detections = []
    input_name = model.get_inputs()[0].name
    
    input_tensor, scale = preprocess_image(frame, slice_size)
    outputs = model.run(None, {input_name: input_tensor})
    slice_dets = postprocess_detections(outputs, scale, conf_threshold, slice_offset=(0, 0))
    all_detections.extend(slice_dets)
    
    t_inference = time.time() - t_start
    print(f"[YOLO]   Done: {len(all_detections)} detections in {t_inference:.2f}s")
    
    # Apply NMS
    merged_detections = apply_nms(all_detections, iou_threshold)
    print(f"[YOLO]   NMS: {len(all_detections)} -> {len(merged_detections)}")
    
    return merged_detections


@profile
def apply_nms(
    detections: List[Dict],
    iou_threshold: float = 0.5
) -> List[Dict]:
    """Apply Non-Maximum Suppression to merge overlapping detections."""
    if not detections:
        return []
    
    # Convert to arrays for NMS
    boxes = np.array([d['bbox'] for d in detections])
    scores = np.array([d['confidence'] for d in detections])
    
    # Use OpenCV's NMS
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores.tolist(),
        score_threshold=0.0,
        nms_threshold=iou_threshold
    )
    
    if len(indices) == 0:
        return []
    
    # Handle different OpenCV versions
    if isinstance(indices, np.ndarray):
        indices = indices.flatten()
    else:
        indices = [i[0] if isinstance(i, (list, tuple)) else i for i in indices]
    
    return [detections[i] for i in indices]


def draw_yolo_detections(
    frame: np.ndarray,
    detections: List[Dict],
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2
) -> np.ndarray:
    """Draw YOLO OBB detections on frame with rotated boxes."""
    display = frame.copy()
    
    for det in detections:
        conf = det['confidence']
        
        # Draw oriented bounding box if available
        obb = det.get('obb')
        if obb and 'corners' in obb:
            corners = obb['corners']
            # Convert corners to integer numpy array for polylines
            pts = np.array([[int(c[0]), int(c[1])] for c in corners], dtype=np.int32)
            cv2.polylines(display, [pts], isClosed=True, color=color, thickness=thickness)
            
            # Draw center point
            cx, cy = int(obb['cx']), int(obb['cy'])
            cv2.circle(display, (cx, cy), 4, (0, 0, 255), -1)
            
            # Label position at first corner
            label_pos = (int(corners[0][0]), int(corners[0][1]) - 5)
        else:
            # Fallback to axis-aligned bbox
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
            label_pos = (x1, y1 - 5)
        
        # Draw confidence label
        label = f"OBB: {conf:.2f}"
        cv2.putText(display, label, label_pos,
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return display


def save_detection_crops(
    frame: np.ndarray,
    detections: List[Dict],
    output_dir: str = "detection_crops",
    frame_id: int = 0,
    padding: int = 20
) -> List[str]:
    """Save cropped regions of each detection for review.
    
    Args:
        frame: Source image (BGR)
        detections: List of detection dicts with 'bbox' and 'confidence'
        output_dir: Directory to save crops
        frame_id: Frame number for filename
        padding: Pixels to add around each detection
        
    Returns:
        List of saved file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    h, w = frame.shape[:2]
    saved_paths = []
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        
        # Add padding (clamped to image bounds)
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        crop = frame[y1:y2, x1:x2]
        
        conf = det['confidence']
        filename = f"frame{frame_id:06d}_det{i:02d}_conf{conf:.2f}.jpg"
        filepath = output_path / filename
        cv2.imwrite(str(filepath), crop)
        saved_paths.append(str(filepath))
    
    if saved_paths:
        print(f"[YOLO] Saved {len(saved_paths)} detection crops to {output_dir}/")
    
    return saved_paths
