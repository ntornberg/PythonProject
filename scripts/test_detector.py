import sys
from pathlib import Path

import cv2


def main():
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from target_detection.yolo_detector import load_yolo_model, run_sliced_inference

    frame = cv2.imread(r"output/frame_cache/frame_004536.png")
    print(f"Frame: {frame.shape}")

    model = load_yolo_model()
    if model:
        print()
        dets = run_sliced_inference(frame, model, conf_threshold=0.5)
        print(f"\nDetections: {len(dets)}")
        for d in dets[:5]:
            obb = d["obb"]
            print(
                f"  conf={d['confidence']:.3f}, center=({obb['cx']:.0f},{obb['cy']:.0f}), "
                f"angle={obb['angle']:.3f} rad"
            )


if __name__ == "__main__":
    main()

