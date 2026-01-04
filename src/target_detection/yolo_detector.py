"""
YOLO-based detection with slicing for high-resolution inference.

Uses ONNX Runtime with DirectML for GPU acceleration on Qualcomm/AMD/Intel GPUs.
Custom YOLO-Pose model with 1 keypoint (center).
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
    """Postprocess YOLO-Pose ONNX output.
    
    YOLO-Pose output format: (1, num_detections, 56) where 56 = 4 (box) + 1 (conf) + 51 (17 keypoints * 3)
    For our 1-keypoint model: (1, num_detections, 8) where 8 = 4 (box) + 1 (conf) + 3 (1 keypoint * 3)
    """
    detections = []
    
    # Output shape: (1, 8400, 8) or similar - transpose to (1, 8, 8400)
    output = outputs[0].squeeze()
    
    # Handle different output shapes
    #if len(output.shape) == 3:
    #    if output.shape[1] > output.shape[2]:
            # Shape is (1, 8400, 8) -> transpose to (1, 8, 8400)
    #        output = np.transpose(output, (0, 2, 1))
    #    # Now shape is (1, 8, 8400)
    #    output = output[0]  # (8, 8400)
    #elif len(output.shape) == 2:
    #    if output.shape[0] > output.shape[1]:
    #        output = output.T  # Transpose to (features, detections)
    if output.shape[0] < output.shape[1]:
        output = output.T
    
    mask = output[:, 4] >= conf_threshold
    valid_dets = output[mask]
    if len(valid_dets) == 0:
        return []
    
    cx = valid_dets[:, 0] / scale
    cy = valid_dets[:, 1] / scale
    w  = valid_dets[:, 2] / scale
    h  = valid_dets[:, 3] / scale

    x1 = (cx - w / 2) + slice_offset[0]
    y1 = (cy - h / 2) + slice_offset[1]
    x2 = (cx + w / 2) + slice_offset[0]
    y2 = (cy + h / 2) + slice_offset[1]

    scores = valid_dets[:, 4]
    detections = []
    # Extract components
    # Format: cx, cy, w, h, conf, [kp_x, kp_y, kp_vis]
    for i in range(len(valid_dets)):
        det = {
            'bbox': (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
            'confidence': float(scores[i]),
            'class_id': 0,
            'keypoint': None
        }
        # Handle keypoints if they exist (cols 5,6,7)
        if valid_dets.shape[1] >= 8:
            kp_x = valid_dets[i, 5] / scale + slice_offset[0]
            kp_y = valid_dets[i, 6] / scale + slice_offset[1]
            kp_vis = valid_dets[i, 7]
            det['keypoint'] = (float(kp_x), float(kp_y), float(kp_vis))
            
        detections.append(det)
    
    return detections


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
    
    resize_scale = 1.0
    #frame_resized = cv2.resize(frame, (0, 0), fx=resize_scale, fy=resize_scale)
    h, w = frame.shape[:2]
    
    #slices = generate_slices((h, w), slice_size, overlap)
    
    #print(f"[YOLO] Inference on {len(slices)} slices for {w}x{h} frame...", flush=True)
    t_start = time.time()
    
    all_detections = []
    input_name = model.get_inputs()[0].name
    
    input_tensor, scale = preprocess_image(frame, slice_size)
    outputs = model.run(None, {input_name: input_tensor})
    slice_dets = postprocess_detections(outputs, scale, conf_threshold, slice_offset=(0, 0))
    all_detections.extend(slice_dets)
    
    # Scale coordinates back
    # for det in all_detections:
    #    x1, y1, x2, y2 = det['bbox']
    #    det['bbox'] = (x1 / resize_scale, y1 / resize_scale, x2 / resize_scale, y2 / resize_scale)
    #    if det.get('keypoint') is not None:
    #        kp_x, kp_y, kp_vis = det['keypoint']
    #        det['keypoint'] = (kp_x / resize_scale, kp_y / resize_scale, kp_vis)
    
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
    """Draw YOLO detections on frame."""
    display = frame.copy()
    
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        conf = det['confidence']
        
        # Draw bounding box
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
        
        # Draw confidence label
        label = f"YOLO: {conf:.2f}"
        cv2.putText(display, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw keypoint (center) if available
        kp = det.get('keypoint')
        if kp is not None:
            kp_x, kp_y, kp_vis = kp
            if kp_vis > 0.5:  # Only draw if visible
                cv2.circle(display, (int(kp_x), int(kp_y)), 5, (0, 0, 255), -1)
                cv2.circle(display, (int(kp_x), int(kp_y)), 8, (255, 255, 255), 2)
    
    return display
