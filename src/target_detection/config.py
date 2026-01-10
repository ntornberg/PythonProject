"""
Configuration for target detection pipeline.
Centralized paths, modes, and detection parameters.
"""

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
RUN_MODE = 'second'

# ============== PREVIEW MODE ==============
# Set to False to skip all preview windows and debug displays for faster processing
PREVIEW_MODE = True
DEFAULT_DISPLAY_SCALE = 1.0  # Default zoom level for preview windows

# First pass settings
FIRST_PASS_FRAME_SKIP = 3  # Process every Nth GPS frame
FIRST_PASS_START_TIME = 2 * 60 + 30  # Start at 2:30 (seconds)

# ============== YOLO DETECTION ==============
# Path to trained YOLO-OBB model export (Oriented Bounding Box).
# OBB outputs: (cx, cy, w, h, angle) - rotated boxes for better target fitting
YOLO_ONNX_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "yolo_model"
    / "obb_run01_optimized"
    / "obb_run01_optimized"
    / "weights"
    / "best.onnx"
)
# Slicing parameters for high-resolution inference
YOLO_SLICE_SIZE = 1280  # Tile size (matches training imgsz)
YOLO_SLICE_OVERLAP = 0.0  # No overlap needed for single pass
YOLO_CONFIDENCE = 0.5  # Confidence threshold for detections
YOLO_IOU_THRESHOLD = 0.5  # IoU threshold for NMS merging

# ============== DETECTION CROP SAVING ==============
# Save cropped detection images for review
SAVE_DETECTION_CROPS = True
DETECTION_CROPS_DIR = OUTPUT_DIR / "detection_crops"

