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
    PREVIEW_MODE, USE_YOLO_DETECTION
)
from .yolo_detector import (
    is_yolo_available, load_yolo_model, run_sliced_inference, draw_yolo_detections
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
from .utils.geo import TARGET_OBJECT_POINTS, get_camera_matrix, FRAME_W, FRAME_H, undistort_points_fisheye


# Local constants for second pass
DEFAULT_PADDING = 50
SECOND_PASS_FRAME_SKIP = 2  # Process every Nth detection
SECOND_PASS_SCALE = 1.0  # Full resolution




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
    
    # Load YOLO model if enabled
    yolo_model = None
    if USE_YOLO_DETECTION and is_yolo_available():
        yolo_model = load_yolo_model()
        if yolo_model:
            print("YOLO slicing detection ENABLED")
        else:
            print("YOLO model not found, using classical detection only")
    else:
        print("YOLO detection disabled or unavailable")
    if PREVIEW_MODE:
        print("Controls: any key = next, 'q' = quit, 's' = save, 'v' = toggle viz")

    # Get video info
    video_info = get_video_info(video_path)
    width, height = video_info['width'], video_info['height']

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
    print(f"Batch extracting {len(frame_numbers)} frames...", flush=True)
    import sys
    sys.stdout.flush()
    try:
        frames_cache, (cached_width, cached_height) = batch_extract_frames(
            video_path, frame_numbers, scale_factor=SECOND_PASS_SCALE
        )
        sys.stdout.flush()
        print("[DEBUG] batch_extract_frames returned OK", flush=True)
        sys.stdout.flush()
        with open("debug_checkpoint.txt", "a") as f:
            f.write("second_pass.py: after batch_extract_frames returned\n")
    except Exception as e:
        print(f"[ERROR] batch_extract_frames failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise
    
    print(f"Extracted {len(frames_cache)} frames into cache ({cached_width}x{cached_height})", flush=True)
    sys.stdout.flush()

    width, height = cached_width, cached_height
    show_viz = PREVIEW_MODE
    
    print("[DEBUG] About to create trackbars...", flush=True)
    sys.stdout.flush()
    # Create tuning window only when ready to display (after all loading)
    if PREVIEW_MODE:
        create_trackbars('Tuning')
        def nothing(x): pass
        cv2.createTrackbar('Padding', 'Tuning', DEFAULT_PADDING, 200, nothing)
        cv2.createTrackbar('MinLineLen', 'Tuning', 20, 200, nothing)
        cv2.createTrackbar('MergeGap', 'Tuning', 15, 100, nothing)
    print("[DEBUG] Trackbars created", flush=True)

    # Progress tracking
    frames_with_valid_detections = 0
    total_rois_processed = 0
    total_rois_passed = 0
    pnp_data_all = {}  # Collect PnP data for all frames

    # YOLO warmup - force initialization with a small test image
    if yolo_model is not None:
        import time as _time
        print("\n[YOLO] Running warmup inference...", flush=True)
        t_warmup = _time.time()
        warmup_img = np.zeros((640, 640, 3), dtype=np.uint8)
        # Run through sliced inference with small image (no slicing needed)
        _ = run_sliced_inference(warmup_img, model=yolo_model, verbose=False)
        print(f"[YOLO] Warmup done in {_time.time() - t_warmup:.2f}s", flush=True)

    print(f"\n[DEBUG] Starting main processing loop with {len(frames_to_process)} frames...", flush=True)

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
        frame_pnp_data = []  # Collect PnP data for this frame
        padding = cv2.getTrackbarPos('Padding', 'Tuning') if PREVIEW_MODE else DEFAULT_PADDING

        # Run YOLO sliced inference on full frame if available
        yolo_detections = []
        if yolo_model is not None:
            import time as _time
            print(f"\n  [DEBUG] Starting YOLO inference for frame {frame_number}...", flush=True)
            t_yolo_start = _time.time()
            yolo_detections = run_sliced_inference(
                frame, model=yolo_model, verbose=False
            )
            t_yolo_end = _time.time()
            print(f"  [DEBUG] YOLO inference took {t_yolo_end - t_yolo_start:.2f}s, found {len(yolo_detections)} detections", flush=True)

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
            
            # PnP pose estimation
            pose_result = None
            if shi_tomasi_result['is_valid_x_pattern']:
                try:
                    # Get corner points in ROI-local coordinates, convert to frame-global
                    tl = shi_tomasi_result.get('tl')
                    bl = shi_tomasi_result.get('bl')
                    br = shi_tomasi_result.get('br')
                    tr = shi_tomasi_result.get('tr')
                    
                    if all(p is not None for p in [tl, bl, br, tr]):
                        # Convert ROI-local to frame-global coordinates
                        pnp_img = np.array([
                            [x1 + tl[0], y1 + tl[1]],
                            [x1 + bl[0], y1 + bl[1]],
                            [x1 + br[0], y1 + br[1]],
                            [x1 + tr[0], y1 + tr[1]]
                        ], dtype=np.float32)
                        
                        # Debug: print corner coordinates
                        print(f"\n  PnP corners (frame coords): TL={pnp_img[0]}, BR={pnp_img[2]}")
                        print(f"  ROI: x1={x1}, y1={y1}, size={x2-x1}x{y2-y1}")
                        print(f"  ROI-local corners: tl={tl}, br={br}")
                        
                        # Get camera matrix (for full frame resolution)
                        camera_matrix = get_camera_matrix(width, height)
                        # Fisheye distortion coefficients (k1, k2, k3, k4)
                        fisheye_dist_coeffs = np.zeros((4, 1), dtype=np.float64)
                        
                        print(f"  Camera matrix: f={camera_matrix[0,0]:.0f}, cx={camera_matrix[0,2]:.0f}, cy={camera_matrix[1,2]:.0f}")
                        
                        # Use fisheye solvePnP - this gave best results (17-27m distances)
                        obj_pts = TARGET_OBJECT_POINTS.reshape(-1, 1, 3).astype(np.float64)
                        img_pts = pnp_img.reshape(-1, 1, 2).astype(np.float64)
                        
                        retval, rvec, tvec = cv2.fisheye.solvePnP(
                            obj_pts,
                            img_pts,
                            camera_matrix.astype(np.float64),
                            fisheye_dist_coeffs
                        )
                        
                        if retval:
                            print(f"  Fisheye PnP tvec: {tvec.flatten()}")
                            print(f"  Fisheye PnP distance: {np.linalg.norm(tvec):.2f}m")
                            
                            R_target_to_cam, _ = cv2.Rodrigues(rvec)

                            target_up = np.array([0, 0, 1], dtype="float32")
                            grav_vector_computed = -np.dot(R_target_to_cam, target_up)
                            pose_result = {
                                'rvec': rvec,
                                'tvec': tvec,
                                'distance': np.linalg.norm(tvec),
                                'grav_vector_computed': grav_vector_computed.tolist(),
                                'corners': pnp_img  # Store the corner pixels for debugging
                            }


                            
                except Exception as e:
                    print(f"PnP failed for ROI {i}: {e}")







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
                'rejection_reason': rejection_reason,
                'pose_result': pose_result 
            })

            if passed:
                total_rois_passed += 1
                
                # Collect PnP data if available
                if pose_result is not None and pose_result.get('tvec') is not None:
                    frame_pnp_data.append({
                        'detection_index': i,
                        'tvec': pose_result['tvec'].flatten().tolist(),
                        'distance': float(pose_result['distance'])
                    })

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
                    
                    # Add PnP pose data if available
                    if pose_result is not None and pose_result.get('tvec') is not None:
                        full_det["pnp_tvec"] = pose_result['tvec'].flatten().tolist()
                        full_det["pnp_distance"] = float(pose_result['distance'])
                        # Also store the corner pixels used for PnP
                        pnp_corners = pose_result.get('corners')
                        if pnp_corners is not None:
                            full_det["pnp_corners"] = pnp_corners.tolist()
                    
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

        # Add YOLO detections to refined detections
        for yolo_det in yolo_detections:
            x1, y1, x2, y2 = [int(v) for v in yolo_det['bbox']]
            w, h = x2 - x1, y2 - y1
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Use keypoint as center if available
            kp = yolo_det.get('keypoint')
            if kp is not None and kp[2] > 0.5:  # visibility > 0.5
                center_x = int(kp[0])
                center_y = int(kp[1])
            
            yolo_full_det = {
                "x": x1,
                "y": y1,
                "w": w,
                "h": h,
                "area": w * h,
                "vertices": -1,  # Mark as YOLO detection
                "circularity": 0,
                "aspect_ratio": round(w / h if h > 0 else 0, 3),
                "extent": 0,
                "solidity": 0,
                "center_x": center_x,
                "center_y": center_y,
                "detection_method": "yolo",
                "yolo_confidence": yolo_det['confidence']
            }
            
            # Add keypoint data
            if kp is not None:
                yolo_full_det["yolo_keypoint"] = {
                    "x": kp[0],
                    "y": kp[1],
                    "visibility": kp[2]
                }
            
            frame_refined_detections.append(yolo_full_det)

        if frame_refined_detections:
            refined_detections.append({
                "frame_number": frame_number,
                "detections": frame_refined_detections
            })
        
        # Store PnP data for this frame if any valid poses
        if frame_pnp_data:
            pnp_data_all[frame_number] = frame_pnp_data

        # Visualization
        if show_viz:
            _show_second_pass_visualization(
                frame, roi_data_list, frame_refined_detections,
                frame_number, frame_idx, len(all_detections), len(detections),
                yolo_detections=yolo_detections
            )

            # Handle keyboard input
            quit_requested = _handle_second_pass_keyboard(
                roi_data_list, refined_detections, output_path,
                frame_number, frame_idx, len(all_detections), len(detections),
                frame, frame_refined_detections, yolo_detections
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
    print(f"(PnP pose data embedded in detections)")
    print("=" * 50)

    return refined_detections


def _show_second_pass_visualization(frame, roi_data_list, refined_detections,
                                    frame_number, frame_idx, total_frames, num_detections,
                                    yolo_detections=None):
    """Show visualization windows for second pass."""
    if yolo_detections is None:
        yolo_detections = []
    # Keep a clean copy before any drawing for analysis
    frame_clean = frame.copy()
    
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

    # Draw YOLO detections on main frame
    if yolo_detections:
        frame = draw_yolo_detections(frame, yolo_detections)

    # Add info overlay
    yolo_count = len(yolo_detections) if yolo_detections else 0
    cv2.putText(frame, f"Frame: {frame_number} ({frame_idx+1}/{total_frames}) | "
               f"Original: {num_detections} | Refined: {len(refined_detections)} | YOLO: {yolo_count}",
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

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
                                    num_detections=None, frame=None, frame_refined_detections=None,
                                    yolo_detections=None):
    """Handle keyboard input for second pass. Returns True if quit requested."""
    if yolo_detections is None:
        yolo_detections = []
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
                
                # Draw YOLO detections first
                if yolo_detections:
                    frame_copy = draw_yolo_detections(frame_copy, yolo_detections)
                
                # Then draw refined detections on top
                for rd_det in frame_refined_detections or []:
                    draw_refined_detection(frame_copy, rd_det)
                
                yolo_count = len(yolo_detections) if yolo_detections else 0
                cv2.putText(frame_copy, f"Frame: {frame_number} ({frame_idx+1}/{total_frames}) | "
                           f"Original: {num_detections} | Refined: {len(frame_refined_detections or [])} | YOLO: {yolo_count}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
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
