"""
Configuration for target detection pipeline.
Centralized paths, modes, and detection parameters.
"""

import os
from pathlib import Path

# ============== PATHS ==============
# Base project directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Video source
VIDEO_PATH = r"C:\Users\koala\Downloads\100GOPRO\100GOPRO\GX010007.MP4"

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Input files
TELEMETRY_PATH = DATA_DIR / "telemetry" / "c1a3188d-6d47-46c9-a32d-03b61d8feac9_telemetry.json"

# Output files
DETECTIONS_PATH = OUTPUT_DIR / "detections.json"
REFINED_PATH = OUTPUT_DIR / "refined_detections.json"

# ============== RUN MODE ==============
# Options: 'first', 'second', 'both'
RUN_MODE = 'first'

# ============== PREVIEW MODE ==============
# Set to False to skip all preview windows and debug displays for faster processing
PREVIEW_MODE = True
DEFAULT_DISPLAY_SCALE = 1.0  # Default zoom level for preview windows

# ============== DETECTION PARAMETERS ==============
DEFAULT_FIRST_PASS_PARAMS = {
    'blur': 5,
    'thresh': 127,
    'min_area': 100,
    'max_area': 5000,
    'min_vertices': 4,
    'max_vertices': 4
}

# First pass settings
FIRST_PASS_SCALE = 0.5  # Process at half resolution for speed
FIRST_PASS_FRAME_SKIP = 3  # Process every Nth GPS frame
FIRST_PASS_START_TIME = 2 * 60 + 30  # Start at 2:30 (seconds)

# X-pattern validation thresholds
PARALLEL_THRESHOLD_DEG = 5  # Max angle diff for parallel sides
DIAGONAL_MID_THRESHOLD_PX = 15  # Max distance from diagonal intersection to midpoint

# ============== YOLO DETECTION ==============
# Enable YOLO-based detection in second pass
USE_YOLO_DETECTION = True

# Path to trained YOLO-OBB model (Oriented Bounding Box)
# OBB outputs: (cx, cy, w, h, angle) - rotated boxes for better target fitting
YOLO_MODEL_PATH = PROJECT_ROOT / "scripts" / "yolo_model" / "obb_run01-20260105T005701Z-3-001" / "obb_run01" / "weights" / "best.pt"
#YOLO_ONNX_PATH = PROJECT_ROOT / "scripts" / "yolo_model" / "obb_run01-20260105T005701Z-3-001" / "obb_run01" / "weights" / "best.onnx"
YOLO_ONNX_PATH = PROJECT_ROOT / "scripts" / "yolo_model" / "best - Copy.onnx"
# Slicing parameters for high-resolution inference
YOLO_SLICE_SIZE = 1280  # Tile size (matches training imgsz)
YOLO_SLICE_OVERLAP = 0.0  # No overlap needed for single pass
YOLO_CONFIDENCE = 0.25  # Confidence threshold for detections
YOLO_IOU_THRESHOLD = 0.5  # IoU threshold for NMS merging

# ============== DETECTION CROP SAVING ==============
# Save cropped detection images for review
SAVE_DETECTION_CROPS = False
DETECTION_CROPS_DIR = OUTPUT_DIR / "detection_crops"

