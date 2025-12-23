"""
First pass detection - scan video at reduced resolution to find candidates.

Processes GPS frames from telemetry, extracts at lower resolution for speed,
and identifies potential target locations for second pass validation.
"""

import json
import cv2

from .config import (
    VIDEO_PATH, TELEMETRY_PATH, DETECTIONS_PATH,
    PREVIEW_MODE, DEFAULT_FIRST_PASS_PARAMS,
    FIRST_PASS_SCALE, FIRST_PASS_FRAME_SKIP, FIRST_PASS_START_TIME
)
from .telemetry import load_valid_gps_frames
from .utils.video import batch_extract_frames, get_video_info
from .utils.detection import (
    process_frame, draw_detections, 
    get_params_from_trackbars, create_trackbars, show_all_visualizations
)
from .visualization import draw_first_pass_overlay, draw_detection_info_box


def run_first_pass(video_path=None, telemetry_path=None, output_path=None):
    """First pass - scan video at lower resolution to find candidate detections.
    
    Uses PyAV batch extraction for ~10-50x faster sequential decoding.
    Only processes frames that have GPS data in the telemetry.
    
    Args:
        video_path: Path to video file (defaults to config.VIDEO_PATH)
        telemetry_path: Path to telemetry JSON (defaults to config.TELEMETRY_PATH)
        output_path: Path to save detections (defaults to config.DETECTIONS_PATH)
        
    Returns:
        List of detection dicts, one per frame with detections
    """
    video_path = video_path or str(VIDEO_PATH)
    telemetry_path = telemetry_path or str(TELEMETRY_PATH)
    output_path = output_path or str(DETECTIONS_PATH)
    
    all_detections = []

    # Load valid GPS frames
    valid_gps_frames = load_valid_gps_frames(telemetry_path)
    gps_frames_sorted = sorted(valid_gps_frames)
    print(f"Loaded {len(gps_frames_sorted)} GPS frames from telemetry")

    # Create tuning window only if preview mode is enabled
    if PREVIEW_MODE:
        create_trackbars('Tuning')

    # Get video info
    video_info = get_video_info(video_path)
    fps = video_info['fps']
    if fps == 0:
        fps = 30

    # Calculate start frame
    start_frame = int(FIRST_PASS_START_TIME * fps)

    # Filter GPS frames
    gps_frames_after_start = [f for f in gps_frames_sorted if f >= start_frame]
    gps_frames_to_process = gps_frames_after_start[::FIRST_PASS_FRAME_SKIP]

    print(f"GPS frames after start time: {len(gps_frames_after_start)}")
    print(f"GPS frames to process (with skip={FIRST_PASS_FRAME_SKIP}): {len(gps_frames_to_process)}")

    print("=== FIRST PASS ===")
    print(f"Processing ONLY GPS frames (every {FIRST_PASS_FRAME_SKIP}th)")
    if PREVIEW_MODE:
        print("Controls: 'q' = quit, 'p' = pause")

    # Batch extract frames
    print(f"\nBatch extracting {len(gps_frames_to_process)} frames at {FIRST_PASS_SCALE:.0%} resolution...")
    frames_cache, (cache_w, cache_h) = batch_extract_frames(
        video_path, 
        gps_frames_to_process, 
        scale_factor=FIRST_PASS_SCALE
    )
    print(f"Extracted {len(frames_cache)} frames ({cache_w}x{cache_h})")
    
    # Compute scale factors
    orig_w, orig_h = video_info['width'], video_info['height']
    scale_x = orig_w / cache_w
    scale_y = orig_h / cache_h
    print(f"Original: {orig_w}x{orig_h}, Cached: {cache_w}x{cache_h}")
    print(f"Scale factors: X={scale_x:.4f}, Y={scale_y:.4f}")

    # Pre-select params function
    if PREVIEW_MODE:
        get_params = lambda: get_params_from_trackbars('Tuning')
    else:
        get_params = lambda: DEFAULT_FIRST_PASS_PARAMS

    frames_processed = 0

    for frame_number in gps_frames_to_process:
        frame = frames_cache.get(frame_number)
        if frame is None:
            print(f"Could not get frame {frame_number} from cache")
            continue

        frames_processed += 1

        # Process frame
        params = get_params()
        result = process_frame(frame, params)

        # Scale detections to original frame size
        frame_detections = []
        for det in result['detections']:
            scaled_det = {
                "x": int(det['x'] * scale_x),
                "y": int(det['y'] * scale_y),
                "w": int(det['w'] * scale_x),
                "h": int(det['h'] * scale_y),
                "area": det['area'],
                "vertices": det['vertices']
            }
            frame_detections.append(scaled_det)

        if frame_detections:
            all_detections.append({
                "frame_number": frame_number,
                "detections": frame_detections
            })

        # Progress indicator (non-preview mode)
        if not PREVIEW_MODE:
            if frames_processed % 50 == 0:
                print(f"\rProcessed {frames_processed}/{len(gps_frames_to_process)} frames, "
                      f"{len(all_detections)} with detections...", end='', flush=True)

        # Preview mode visualization
        if PREVIEW_MODE:
            display = draw_detections(frame, result)
            draw_first_pass_overlay(display, frame_number, frames_processed, len(result['detections']))

            for det_idx, det in enumerate(result['detections']):
                draw_detection_info_box(display, det, det_idx)

            cv2.imshow('Detection Feed', display)
            show_all_visualizations(result, frame)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                cv2.waitKey(-1)

    if PREVIEW_MODE:
        cv2.destroyAllWindows()

    # Save detections
    print()
    with open(output_path, 'w') as f:
        json.dump({
            "video_path": video_path,
            "total_frames_with_detections": len(all_detections),
            "detections": all_detections
        }, f, indent=2)
    
    print(f"First pass complete! Detections saved to {output_path}")
    print(f"Total GPS frames processed: {frames_processed}")
    print(f"Total frames with detections: {len(all_detections)}")

    return all_detections
