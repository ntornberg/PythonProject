"""
Export YOLO OBB model to ONNX format for NPU inference.
Uses nms=True to include post-processing in the ONNX model.
"""

from pathlib import Path

from ultralytics import YOLO

# Load the .pt model
model_path = (
    Path(__file__).parent
    / "yolo_model"
    / "obb_run01_optimized"
    / "obb_run01_optimized"
    / "weights"
    / "best.pt"
)

print(f"Loading model from: {model_path}")
model = YOLO(str(model_path))

print(f"Model task: {model.task}")

print("Exporting to ONNX with NMS included...")
# Export with nms=True to include post-processing
# Output format: (1, 300, 7) where 7 = [cx, cy, w, h, conf, class_id, angle]
model.export(
    format='onnx',
    imgsz=1280,
    simplify=False,
    opset=17,
    nms=True,  # CRITICAL: Include NMS and post-processing in ONNX
)

print("Export complete!")
print("Output format: (1, 300, 7) = [cx, cy, w, h, conf, class_id, angle]")
