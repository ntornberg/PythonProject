"""
Second pass detection - validate ROIs at full resolution.

Processes candidate detections from first pass, extracts ROIs at full resolution,
validates X-pattern geometry using Shi-Tomasi corner detection.
"""

import json
import cv2
import numpy as np

from .config import (
    VIDEO_PATH, TELEMETRY_PATH, DETECTIONS_PATH, REFINED_PATH,
    PREVIEW_MODE
)
from .telemetry import load_valid_gps_frames
from .utils.video import batch_extract_frames, get_video_info
from .utils.detection import (
    process_frame_second_pass, draw_detections_second_pass,
    get_params_from_trackbars, create_trackbars
)
from .x_pattern import detect_x_pattern, get_rejection_reason
from .visualization import (
    draw_shi_tomasi_corners, create_metrics_panel, 
    draw_refined_detection, ScrollableROIViewer,
    show_image, get_display_scale, set_display_scale,
    check_redraw, reset_redraw
)


# Second pass specific settings
SECOND_PASS_FRAME_SKIP = 2  # Process every Nth detection
SECOND_PASS_SCALE = 1.0  # Full resolution
DEFAULT_PADDING = 50


def run_second_pass(video_path=None, detections_path=None, output_path=None,
                   telemetry_path=None, first_pass_detections=None):
    """Second pass - process detected areas at full resolution.
    
    Validates candidate detections using X-pattern geometry checks.
    Only processes frames that have GPS data in the telemetry.
    
    Args:
        video_path: Path to video file (defaults to config.VIDEO_PATH)
        detections_path: Path to first pass detections (defaults to config.DETECTIONS_PATH)
        output_path: Path to save refined detections (defaults to config.REFINED_PATH)
        telemetry_path: Path to telemetry JSON (defaults to config.TELEMETRY_PATH)
        first_pass_detections: List of detections (if None, loads from file)
        
    Returns:
        List of refined detection dicts
    """
    video_path = video_path or str(VIDEO_PATH)
    detections_path = detections_path or str(DETECTIONS_PATH)
    output_path = output_path or str(REFINED_PATH)
    telemetry_path = telemetry_path or str(TELEMETRY_PATH)

    # Load detections
    if first_pass_detections is None:
        with open(detections_path, 'r') as f:
            data = json.load(f)
        all_detections = data['detections']
    else:
        all_detections = first_pass_detections

    # Load valid GPS frames
    valid_gps_frames = load_valid_gps_frames(telemetry_path)
    print(f"Loaded {len(valid_gps_frames)} GPS frames from telemetry")

    print(f"\n=== SECOND PASS ===")
    print(f"Input: {len(all_detections)} frames with detections")
    print("Only processing frames that are exact GPS frames")
    if PREVIEW_MODE:
        print("Controls: any key = next, 'q' = quit, 's' = save, 'v' = toggle viz")

    # Get video info
    video_info = get_video_info(video_path)
    width, height = video_info['width'], video_info['height']

    # Create tuning window
    if PREVIEW_MODE:
        create_trackbars('Tuning')
        def nothing(x): pass
        cv2.createTrackbar('Padding', 'Tuning', DEFAULT_PADDING, 200, nothing)
        cv2.createTrackbar('MinLineLen', 'Tuning', 20, 200, nothing)
        cv2.createTrackbar('MergeGap', 'Tuning', 15, 100, nothing)

    refined_detections = []

    # Filter to GPS frames and apply frame skip
    frames_to_process = []
    frames_skipped_no_gps = 0

    for frame_idx, frame_data in enumerate(all_detections):
        if frame_idx % SECOND_PASS_FRAME_SKIP != 0:
            continue

        frame_number = frame_data['frame_number']
        if frame_number not in valid_gps_frames:
            frames_skipped_no_gps += 1
            continue

        frames_to_process.append((frame_idx, frame_data))

    print(f"Frames to process: {len(frames_to_process)}, skipped (not GPS frame): {frames_skipped_no_gps}")

    # Batch extract frames
    frame_numbers = [fd['frame_number'] for _, fd in frames_to_process]
    print(f"Batch extracting {len(frame_numbers)} frames...")
    frames_cache, (cached_width, cached_height) = batch_extract_frames(
        video_path, frame_numbers, scale_factor=SECOND_PASS_SCALE
    )
    print(f"Extracted {len(frames_cache)} frames into cache ({cached_width}x{cached_height})")

    width, height = cached_width, cached_height
    show_viz = PREVIEW_MODE

    # Progress tracking
    frames_with_valid_detections = 0
    total_rois_processed = 0
    total_rois_passed = 0

    for frame_idx, frame_data in frames_to_process:
        frame_number = frame_data['frame_number']
        detections = frame_data['detections']

        print(f"\rProcessing frame {frame_idx+1}/{len(all_detections)} "
              f"(frame #{frame_number}) - {len(detections)} ROIs...", end='', flush=True)

        frame = frames_cache.get(frame_number)
        if frame is None:
            print(f"\nWARNING: Frame {frame_number} not in cache, skipping...")
            continue

        frame_refined_detections = []
        padding = cv2.getTrackbarPos('Padding', 'Tuning') if PREVIEW_MODE else DEFAULT_PADDING

        roi_data_list = []

        # Process each ROI
        for i, det in enumerate(detections):
            total_rois_processed += 1
            x, y, w, h = det['x'], det['y'], det['w'], det['h']

            # Extract ROI with padding (expand 15% towards top-right)
            extra_right = int(w * 0.15)
            extra_top = int(h * 0.15)

            x1 = max(0, x - padding)
            y1 = max(0, y - padding - extra_top)
            x2 = min(width, x + w + padding + extra_right)
            y2 = min(height, y + h + padding)

            roi = frame[y1:y2, x1:x2].copy()
            if roi.size == 0:
                continue

            # Process ROI
            params = get_params_from_trackbars('Tuning') if PREVIEW_MODE else {}
            result = process_frame_second_pass(roi, params)

            if not result['detections']:
                continue

            # X-pattern detection
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
            shi_tomasi_result = detect_x_pattern(gray_roi)

            # Check validation criteria
            has_4vertex = any(rd['vertices'] == 4 for rd in result['detections'])
            has_valid_pattern = shi_tomasi_result['is_valid_x_pattern']
            passed = has_4vertex and has_valid_pattern

            rejection_reason = get_rejection_reason(shi_tomasi_result, result['detections'])

            # Store ROI data
            roi_data_list.append({
                'index': i,
                'roi': roi,
                'result': result,
                'det': det,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'shi_tomasi': shi_tomasi_result,
                'has_valid_pattern': has_valid_pattern,
                'has_4vertex': has_4vertex,
                'passed': passed,
                'rejection_reason': rejection_reason
            })

            if passed:
                total_rois_passed += 1

                # Collect refined detections
                for rd in result['detections']:
                    if rd['vertices'] != 4:
                        continue

                    aspect_ratio = float(rd['w']) / rd['h'] if rd['h'] > 0 else 0
                    extent = rd.get('extent', float(rd['area']) / (rd['w'] * rd['h']) if (rd['w'] * rd['h']) > 0 else 0)
                    solidity = rd.get('solidity', 0)

                    # Get Shi-Tomasi midpoint in full frame coordinates
                    shi_mid = shi_tomasi_result.get('mid')
                    if shi_mid is not None:
                        mid_x_full = int(x1 + shi_mid[0])
                        mid_y_full = int(y1 + shi_mid[1])
                    else:
                        mid_x_full = x1 + rd['x'] + rd['w'] // 2
                        mid_y_full = y1 + rd['y'] + rd['h'] // 2

                    full_det = {
                        "x": x1 + rd['x'],
                        "y": y1 + rd['y'],
                        "w": rd['w'],
                        "h": rd['h'],
                        "area": rd['area'],
                        "vertices": rd['vertices'],
                        "circularity": rd['circularity'],
                        "aspect_ratio": round(aspect_ratio, 3),
                        "extent": round(extent, 3),
                        "solidity": round(solidity, 3),
                        "center_x": mid_x_full,
                        "center_y": mid_y_full
                    }
                    frame_refined_detections.append(full_det)

        if not roi_data_list:
            continue

        passed_rois = [r for r in roi_data_list if r['passed']]

        if passed_rois:
            frames_with_valid_detections += 1
            print(f"\n  >> Found {len(passed_rois)} valid ROI(s) out of {len(roi_data_list)}! "
                  f"(Total valid frames: {frames_with_valid_detections})")
        else:
            print(f"\n  >> {len(roi_data_list)} ROI(s) - ALL REJECTED")

        if frame_refined_detections:
            refined_detections.append({
                "frame_number": frame_number,
                "detections": frame_refined_detections
            })

        # Visualization
        if show_viz:
            _show_second_pass_visualization(
                frame, roi_data_list, frame_refined_detections,
                frame_number, frame_idx, len(all_detections), len(detections)
            )

            # Handle keyboard input
            quit_requested = _handle_second_pass_keyboard(
                roi_data_list, refined_detections, output_path,
                frame_number, frame_idx, len(all_detections), num_detections,
                frame, frame_refined_detections
            )
            if quit_requested:
                break

    if PREVIEW_MODE:
        cv2.destroyAllWindows()

    # Save and print summary
    print()
    print("=" * 50)
    print("SECOND PASS COMPLETE - SUMMARY")
    print("=" * 50)
    print(f"Total frames processed: {len(frames_to_process)}")
    print(f"Total ROIs processed: {total_rois_processed}")
    print(f"ROIs passing line check: {total_rois_passed} ({100*total_rois_passed/max(1,total_rois_processed):.1f}%)")
    print(f"Frames with valid detections: {frames_with_valid_detections}")

    with open(output_path, 'w') as f:
        json.dump({
            "video_path": video_path,
            "total_frames_with_detections": len(refined_detections),
            "detections": refined_detections
        }, f, indent=2)
    
    print(f"Refined detections saved to: {output_path}")
    print("=" * 50)

    return refined_detections


def _show_second_pass_visualization(frame, roi_data_list, refined_detections,
                                    frame_number, frame_idx, total_frames, num_detections):
    """Show visualization windows for second pass."""
    for roi_data in roi_data_list:
        i = roi_data['index']
        roi = roi_data['roi']
        result = roi_data['result']
        shi_tomasi = roi_data['shi_tomasi']

        # Draw ROI visualization
        roi_display = draw_detections_second_pass(roi, result, show_rejected=True)

        # Draw corner visualization
        corner_display = roi.copy()
        draw_shi_tomasi_corners(corner_display, shi_tomasi)

        # Draw accepted 4-vertex detections
        for rd in result['detections']:
            if rd['vertices'] == 4:
                rx, ry, rw, rh = rd['x'], rd['y'], rd['w'], rd['h']
                cv2.rectangle(roi_display, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)

        scale = 4
        roi_scaled = cv2.resize(roi_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        corner_scaled = cv2.resize(corner_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

        # Create metrics panel
        metrics_panel = create_metrics_panel(roi_data, result['detections'])
        visible_height = max(roi_scaled.shape[0], 700)

        # Store for scrolling
        roi_data['metrics_panel'] = metrics_panel
        roi_data['visible_height'] = visible_height
        roi_data['actual_content_height'] = metrics_panel.shape[0]
        roi_data['scroll_max'] = max(0, metrics_panel.shape[0] - visible_height)
        roi_data['scroll_pos'] = 0
        roi_data['roi_scaled'] = roi_scaled
        roi_data['corner_scaled'] = corner_scaled
        roi_data['panel_width'] = 300

        # Combine ROI and metrics
        _update_combined_display(roi_data)
        show_image(f'ROI {i+1} Corners', corner_scaled)

        binary_scaled = cv2.resize(result['binary'], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        show_image(f'ROI {i+1} Binary', binary_scaled)

        # Draw on main frame
        det = roi_data['det']
        x, y, w, h = det['x'], det['y'], det['w'], det['h']
        x1, y1, x2, y2 = roi_data['x1'], roi_data['y1'], roi_data['x2'], roi_data['y2']
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

    # Draw refined detections on main frame
    for rd in refined_detections:
        draw_refined_detection(frame, rd)

    # Add info overlay
    cv2.putText(frame, f"Frame: {frame_number} ({frame_idx+1}/{total_frames}) | "
               f"Original: {num_detections} | Refined: {len(refined_detections)}",
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    show_image('Full Frame', frame)


def _update_combined_display(roi_data):
    """Update the combined ROI + metrics display."""
    i = roi_data['index']
    metrics_panel = roi_data.get('metrics_panel')
    if metrics_panel is None:
        return

    visible_height = roi_data['visible_height']
    scroll_pos = roi_data.get('scroll_pos', 0)
    scroll_max = roi_data.get('scroll_max', 0)
    panel_width = roi_data.get('panel_width', 300)
    roi_scaled = roi_data.get('roi_scaled')

    if roi_scaled is None:
        return

    # Get visible portion
    metrics_visible = metrics_panel[scroll_pos:scroll_pos + visible_height, :]
    if metrics_visible.shape[0] < visible_height:
        pad = np.zeros((visible_height - metrics_visible.shape[0], panel_width, 3), dtype=np.uint8)
        metrics_visible = np.vstack([metrics_visible, pad])

    # Match heights
    roi_display = roi_scaled.copy()
    if roi_display.shape[0] < visible_height:
        pad = np.zeros((visible_height - roi_display.shape[0], roi_display.shape[1], 3), dtype=np.uint8)
        roi_display = np.vstack([roi_display, pad])
    elif roi_display.shape[0] > visible_height:
        roi_display = roi_display[:visible_height, :]

    combined = np.hstack([roi_display, metrics_visible])

    if scroll_max > 0:
        cv2.putText(combined, f"[Scroll: {scroll_pos}/{scroll_max}] Use W/X keys",
                   (roi_display.shape[1] + 10, visible_height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1)

    show_image(f'ROI {i+1}', combined)


def _handle_second_pass_keyboard(roi_data_list, refined_detections, output_path,
                                    frame_number=None, frame_idx=None, total_frames=None, 
                                    num_detections=None, frame=None, frame_refined_detections=None):
    """Handle keyboard input for second pass. Returns True if quit requested."""
    scroll_step = 50
    reset_redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF

        # Check for redraw signal (mouse drag/wheel)
        if check_redraw():
            for rd in roi_data_list:
                _update_combined_display(rd)
                show_image(f'ROI {rd["index"]+1} Corners', rd['corner_scaled'])
                binary_scaled = cv2.resize(rd['result']['binary'], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                show_image(f'ROI {rd["index"]+1} Binary', binary_scaled)
            
            if frame is not None:
                frame_copy = frame.copy()
                for rd_det in frame_refined_detections or []:
                    draw_refined_detection(frame_copy, rd_det)
                
                cv2.putText(frame_copy, f"Frame: {frame_number} ({frame_idx+1}/{total_frames}) | "
                           f"Original: {num_detections} | Refined: {len(frame_refined_detections or [])}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                show_image('Full Frame', frame_copy)
            
            reset_redraw()

        # Scroll controls
        if key == ord('w') or key == ord('W'):
            for roi_data in roi_data_list:
                if roi_data.get('scroll_max', 0) > 0:
                    roi_data['scroll_pos'] = max(0, roi_data['scroll_pos'] - scroll_step)
                    _update_combined_display(roi_data)
            continue
        elif key == ord('x') or key == ord('X'):
            for roi_data in roi_data_list:
                if roi_data.get('scroll_max', 0) > 0:
                    roi_data['scroll_pos'] = min(roi_data['scroll_max'], roi_data['scroll_pos'] + scroll_step)
                    _update_combined_display(roi_data)
            continue

        # Zoom controls
        elif key == ord('+') or key == ord('='):
            new_scale = get_display_scale() + 0.1
            set_display_scale(new_scale)
            print(f"Zoom level: {new_scale:.2f}x")
            # Redraw triggered by set_display_scale -> check_redraw
            continue
        elif key == ord('-') or key == ord('_'):
            new_scale = get_display_scale() - 0.1
            set_display_scale(new_scale)
            print(f"Zoom level: {new_scale:.2f}x")
            continue

        # Action keys
        if key == ord('q'):
            return True
        elif key == ord('s'):
            with open(output_path, 'w') as f:
                json.dump({
                    "total_frames_with_detections": len(refined_detections),
                    "detections": refined_detections
                }, f, indent=2)
            print(f"\nSaved to {output_path}")
        elif key == ord('v'):
            pass  # Toggle viz handled elsewhere
        elif key != 255:  # Any other key advances
            break

    # Close ROI windows
    for roi_data in roi_data_list:
        i = roi_data['index']
        try:
            cv2.destroyWindow(f'ROI {i+1}')
            cv2.destroyWindow(f'ROI {i+1} Corners')
            cv2.destroyWindow(f'ROI {i+1} Binary')
        except:
            pass

    return False
