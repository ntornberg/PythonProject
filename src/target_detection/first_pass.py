"""
First pass detection - scan video at reduced resolution to find candidates.

Uses streaming mode with PyAV for efficient sequential decoding.
"""

import json
import cv2
import av
import time

from .config import (
    VIDEO_PATH, TELEMETRY_PATH, DETECTIONS_PATH,
    PREVIEW_MODE, DEFAULT_FIRST_PASS_PARAMS,
    FIRST_PASS_SCALE, FIRST_PASS_FRAME_SKIP, FIRST_PASS_START_TIME
)
from .telemetry import load_valid_gps_frames
from .utils.video import get_video_info
from .utils.detection import (
    process_frame, draw_detections, 
    get_params_from_trackbars, create_trackbars, show_all_visualizations
)
from .visualization import (
    draw_first_pass_overlay, draw_detection_info_box,
    show_image, get_display_scale, set_display_scale,
    check_redraw, reset_redraw
)

# Line profiler decorator - no-op if not running under kernprof
try:
    profile
except NameError:
    def profile(func):
        return func


@profile

def run_first_pass(video_path=None, telemetry_path=None, output_path=None):
    """First pass - scan video at lower resolution to find candidate detections.
    
    Uses streaming mode with fast_mode for optimal performance.
    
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
    
    start_time = time.time()
    all_detections = []

    # Load valid GPS frames
    valid_gps_frames = load_valid_gps_frames(telemetry_path)
    gps_frames_sorted = sorted(valid_gps_frames)
    print(f"Loaded {len(gps_frames_sorted)} GPS frames from telemetry")

    # Get video info
    video_info = get_video_info(video_path)
    fps = video_info['fps']
    orig_w, orig_h = video_info['width'], video_info['height']
    if fps == 0:
        fps = 30

    # Calculate start frame
    start_frame = int(FIRST_PASS_START_TIME * fps)

    # Build list of GPS frames to process
    gps_frames_after_start = [f for f in gps_frames_sorted if f >= start_frame]
    gps_frames_to_process = gps_frames_after_start[::FIRST_PASS_FRAME_SKIP]

    print(f"GPS frames after start time: {len(gps_frames_after_start)}")
    print(f"GPS frames to process (with skip={FIRST_PASS_FRAME_SKIP}): {len(gps_frames_to_process)}")

    # Calculate scaled dimensions
    scaled_w = int(orig_w * FIRST_PASS_SCALE)
    scaled_h = int(orig_h * FIRST_PASS_SCALE)
    scale_x = orig_w / scaled_w
    scale_y = orig_h / scaled_h
    print(f"Original: {orig_w}x{orig_h}, Scaled: {scaled_w}x{scaled_h}")

    mode_str = "Streaming" if not PREVIEW_MODE else "Streaming + Preview"
    print(f"=== FIRST PASS ({mode_str}) ===")
    print(f"Processing ONLY GPS frames (every {FIRST_PASS_FRAME_SKIP}th)")
    
    if PREVIEW_MODE:
        create_trackbars('Tuning')
        print("Controls: 'q' = quit, 'p' = pause")

    # Convert to set for O(1) lookup
    gps_frames_set = set(gps_frames_to_process)
    
    # Pre-select params function
    if PREVIEW_MODE:
        get_params = lambda: get_params_from_trackbars('Tuning')
    else:
        get_params = lambda: DEFAULT_FIRST_PASS_PARAMS

    # Open video for streaming
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    stream.thread_count = 0

    # Seek to start frame
    if start_frame > 0:
        target_timestamp = int(start_frame / fps / stream.time_base)
        container.seek(target_timestamp, stream=stream, backward=True, any_frame=False)
        print(f"Seeked to start frame ~{start_frame}")

    frames_processed = 0
    total_to_process = len(gps_frames_to_process)
    max_frame = max(gps_frames_to_process) if gps_frames_to_process else 0

    print(f"\nStreaming video, processing {total_to_process} GPS frames...")

    # Use fast_mode when not in preview
    fast_mode = not PREVIEW_MODE
    
    # Timing accumulators
    time_decode = 0
    time_resize = 0
    time_process = 0
    time_scale = 0

    for decoded_frame in container.decode(video=0):
        current_idx = int(decoded_frame.pts * stream.time_base * fps)

        if current_idx not in gps_frames_set:
            if current_idx > max_frame:
                break
            continue

        # Convert and resize using PyAV reformat (faster than cv2.resize)
        # Use gray8 format in fast_mode for "free" conversion
        decode_format = "gray8" if fast_mode else "bgr24"
        
        t0 = time.perf_counter()
        if FIRST_PASS_SCALE != 1.0:
            frame = decoded_frame.reformat(width=scaled_w, height=scaled_h, format=decode_format).to_ndarray()
        else:
            frame = decoded_frame.to_ndarray(format=decode_format)
        time_resize += time.perf_counter() - t0

        frames_processed += 1

        # Time: Process frame
        t0 = time.perf_counter()
        params = get_params()
        result = process_frame(frame, params, fast_mode=fast_mode)
        time_process += time.perf_counter() - t0

        # Time: Scale detections to original frame size
        t0 = time.perf_counter()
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
        time_scale += time.perf_counter() - t0


        if frame_detections:
            all_detections.append({
                "frame_number": current_idx,
                "detections": frame_detections
            })

        # Progress indicator (non-preview mode)
        if not PREVIEW_MODE:
            if frames_processed % 50 == 0 or frames_processed == total_to_process:
                print(f"\rProcessed {frames_processed}/{total_to_process} frames, "
                      f"{len(all_detections)} with detections...", end='', flush=True)

        # Preview mode visualization
        if PREVIEW_MODE:
            display = draw_detections(frame, result)
            draw_first_pass_overlay(display, current_idx, frames_processed, len(result['detections']))

            for det_idx, det in enumerate(result['detections']):
                draw_detection_info_box(display, det, det_idx)

            show_image('Detection Feed', display)
            show_all_visualizations(result, frame)
            reset_redraw()

            while True:
                key = cv2.waitKey(10) & 0xFF
                if key == ord('q'):
                    container.close()
                    return result_detections
                elif key == ord('p'):
                    # Pause loop
                    print("\nPaused. Click and drag to pan, scroll to zoom. Press 'p' to resume.")
                    while True:
                        sub_key = cv2.waitKey(30) & 0xFF
                        if sub_key == ord('p') or sub_key == ord('q'):
                            key = sub_key
                            break
                        if check_redraw():
                            show_image('Detection Feed', display)
                            show_all_visualizations(result, frame)
                            reset_redraw()
                    if key == ord('q'):
                        container.close()
                        return result_detections
                elif key == ord('+') or key == ord('='):
                    new_scale = get_display_scale() + 0.1
                    set_display_scale(new_scale)
                    print(f"Zoom level: {new_scale:.2f}x")
                elif key == ord('-') or key == ord('_'):
                    new_scale = get_display_scale() - 0.1
                    set_display_scale(new_scale)
                    print(f"Zoom level: {new_scale:.2f}x")
                
                # If play mode, break after 30ms or if redraw requested
                if key == 255: # No key pressed
                    if check_redraw():
                        show_image('Detection Feed', display)
                        show_all_visualizations(result, frame)
                        reset_redraw()
                    # After 3 frames (30ms), advance to next frame
                    # We use a counter or just break if not paused
                    break
                else:
                    # Key was pressed, handle it and maybe break or continue
                    break

    container.close()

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

    end_time = time.time()
    elapsed = end_time - start_time
    print(f"\nFirst Pass Total Time: {elapsed:.2f} seconds")
    print(f"Speed: {frames_processed / elapsed:.2f} fps")
    
    # Detailed timing breakdown
    print(f"\n--- Timing Breakdown ---")
    print(f"  Resize/Convert: {time_resize:.2f}s ({100*time_resize/elapsed:.1f}%)")
    print(f"  Process Frame:  {time_process:.2f}s ({100*time_process/elapsed:.1f}%)")
    print(f"  Scale Results:  {time_scale:.2f}s ({100*time_scale/elapsed:.1f}%)")
    other_time = elapsed - time_resize - time_process - time_scale
    print(f"  Other (decode): {other_time:.2f}s ({100*other_time/elapsed:.1f}%)")

    return all_detections
