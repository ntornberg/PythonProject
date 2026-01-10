"""
Second pass detection - validate ROIs at full resolution.

Processes candidate detections from first pass, extracts ROIs at full resolution,
validates geometry using Otsu threshold + convex hull + polygon approximation to find 4 vertices.
"""

import json
import cv2
import numpy as np
from typing import List, Dict, Optional, Union
from .detection import Detection, FrameDetections, DetectionMethod, Keypoint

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
from .utils.geo import TARGET_OBJECT_POINTS, get_camera_matrix, FRAME_W, FRAME_H, undistort_points_fisheye

# Local constants for second pass
DEFAULT_PADDING = 50
SECOND_PASS_FRAME_SKIP = 2  # Process every Nth detection
SECOND_PASS_SCALE = 1.0  # Full resolution


def identify_corners(pts):
    """Identify corner positions (TL, TR, BL, BR, MID) from 5 detected points.

    Args:
        pts: Array of 5 points, shape (5, 2)

    Returns:
        Dict with tl, tr, bl, br, mid arrays, or None if corners aren't unique
    """
    sums = pts[:, 0] + pts[:, 1]
    diffs = pts[:, 0] - pts[:, 1]

    tl_idx = int(np.argmin(sums))  # top-left: smallest x+y
    br_idx = int(np.argmax(sums))  # bottom-right: largest x+y
    tr_idx = int(np.argmax(diffs))  # top-right: largest x-y
    bl_idx = int(np.argmin(diffs))  # bottom-left: smallest x-y

    return {
        'tl': pts[tl_idx],
        'tr': pts[tr_idx],
        'bl': pts[bl_idx],
        'br': pts[br_idx]
    }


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
        # Convert FrameDetections to dicts if needed
        all_detections = [
            fd.to_dict() if isinstance(fd, FrameDetections) else fd
            for fd in first_pass_detections
        ]

    # Load valid GPS frames
    valid_gps_frames = load_valid_gps_frames(telemetry_path)
    print(f"Loaded {len(valid_gps_frames)} GPS frames from telemetry")

    print(f"\n=== SECOND PASS ===")
    print(f"Input: {len(all_detections)} frames with detections")
    print("Only processing frames that are exact GPS frames")

    # YOLO model loaded later to avoid PyAV conflict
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

    try:
        # Enable limited threading (fixed in video.py) for speed
        frames_cache, (cached_width, cached_height) = batch_extract_frames(
            video_path, frame_numbers, scale_factor=SECOND_PASS_SCALE,
            use_threading=True
        )
    except Exception as e:
        print(f"[ERROR] batch_extract_frames failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise

    print(f"Extracted {len(frames_cache)} frames into cache ({cached_width}x{cached_height})", flush=True)

    width, height = cached_width, cached_height
    show_viz = PREVIEW_MODE

    print("[DEBUG] About to create trackbars...", flush=True)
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

    print(f"\n[DEBUG] Starting main processing loop with {len(frames_to_process)} frames...", flush=True)

    for frame_idx, frame_data in frames_to_process:
        frame_number = frame_data['frame_number']
        detections = frame_data['detections']

        print(f"\rProcessing frame {frame_idx + 1}/{len(all_detections)} "
              f"(frame #{frame_number}) - {len(detections)} ROIs...", end='', flush=True)

        frame = frames_cache.get(frame_number)
        if frame is None:
            print(f"\nWARNING: Frame {frame_number} not in cache, skipping...")
            continue

        frame_refined_detections = []
        frame_pnp_data = []  # Collect PnP data for this frame
        padding = int(cv2.getTrackbarPos('Padding', 'Tuning') if PREVIEW_MODE else DEFAULT_PADDING)

        roi_data_list = []
        
        # Process each ROI
        for i, det in enumerate(detections):
            total_rois_processed += 1
            x, y, w, h = int(det['x']), int(det['y']), int(det['w']), int(det['h'])

            # Extract ROI with padding (expand 15% towards top-right)
            extra_right = int(w * 0)
            extra_top = int(h * 0)

            x1 = int(max(0, x - padding))
            y1 = int(max(0, y - padding - extra_top))
            x2 = int(min(width, x + w + padding + extra_right))
            y2 = int(min(height, y + h + padding))

            roi = frame[y1:y2, x1:x2].copy()
            roi_no_padding = frame[y:y+h, x:x+w].copy()
            if roi.size == 0:
                continue

            gray = cv2.cvtColor(roi_no_padding, cv2.COLOR_BGR2GRAY)

            # Calculate histogram for ROI
            hist_roi = cv2.calcHist([gray], [0], None, [256], [0, 256])
            
            # Calculate histogram for background (non-ROI area)
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mask = np.ones(gray_frame.shape, dtype=np.uint8) * 255
            mask[y1:y2, x1:x2] = 0  # Zero out ROI area
            hist_bg = cv2.calcHist([gray_frame], [0], mask, [256], [0, 256])
            
            # Draw histograms side by side (non-blocking visualization with OpenCV)
            if PREVIEW_MODE:
                hist_img = np.zeros((300, 1024, 3), dtype=np.uint8)  # Wider for side-by-side
                
                # ROI histogram (left side, green)
                hist_roi_flat = hist_roi.flatten()
                hist_roi_max = hist_roi_flat.max() if hist_roi_flat.max() > 0 else 1
                hist_roi_norm = (hist_roi_flat / hist_roi_max * 300).astype(int)
                
                for j in range(255):
                    pt1 = (j * 2, 300 - hist_roi_norm[j])
                    pt2 = ((j + 1) * 2, 300 - hist_roi_norm[j + 1])
                    cv2.line(hist_img, pt1, pt2, (0, 255, 0), 1)
                
                # Background histogram (right side, blue)
                hist_bg_flat = hist_bg.flatten()
                hist_bg_max = hist_bg_flat.max() if hist_bg_flat.max() > 0 else 1
                hist_bg_norm = (hist_bg_flat / hist_bg_max * 300).astype(int)
                
                for j in range(255):
                    pt1 = (j * 2 + 512, 300 - hist_bg_norm[j])
                    pt2 = ((j + 1) * 2 + 512, 300 - hist_bg_norm[j + 1])
                    cv2.line(hist_img, pt1, pt2, (255, 0, 0), 1)
                
                # Add divider line
                cv2.line(hist_img, (512, 0), (512, 300), (128, 128, 128), 1)
                
                # Labels
                cv2.putText(hist_img, "ROI Histogram (Green)", (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                cv2.putText(hist_img, "Background Histogram (Blue)", (522, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
                cv2.putText(hist_img, "Bins: 0-255", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                show_image(f'ROI {i} Histogram Comparison', hist_img)

            # 4-vertex detection using Otsu + Convex Hull
            full_frame_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Apply Otsu threshold
            threshold_value, otsu_thresh = cv2.threshold(full_frame_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            kernel = np.ones((3,3), np.uint8)
            otsu_thresh = cv2.morphologyEx(otsu_thresh, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(otsu_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Analyze connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(otsu_thresh, connectivity=8)
            
            # Visualize connected components
            if PREVIEW_MODE:
                # Create color-coded component visualization
                component_img = np.zeros((otsu_thresh.shape[0], otsu_thresh.shape[1], 3), dtype=np.uint8)
                
                # Generate distinct colors for each component (skip background label 0)
                colors = np.random.randint(0, 255, size=(num_labels, 3), dtype=np.uint8)
                colors[0] = [0, 0, 0]  # Background is black
                
                # Color each component
                for label_id in range(1, num_labels):
                    component_img[labels == label_id] = colors[label_id]
                
                # Draw component stats
                stats_img = component_img.copy()
                for label_id in range(1, num_labels):
                    # Stats format: [left, top, width, height, area]
                    x = int(stats[label_id, 0])  # left
                    y = int(stats[label_id, 1])  # top
                    w = int(stats[label_id, 2])  # width
                    h = int(stats[label_id, 3])  # height
                    area = int(stats[label_id, 4])  # area
                    cx, cy = int(centroids[label_id, 0]), int(centroids[label_id, 1])
                    
                    # Draw bounding box
                    cv2.rectangle(stats_img, (x, y), (x + w, y + h), colors[label_id].tolist(), 2)
                    
                    # Draw centroid
                    cv2.circle(stats_img, (cx, cy), 5, colors[label_id].tolist(), -1)
                    
                    # Draw label and area
                    label_text = f"L{label_id}: {area}px"
                    cv2.putText(stats_img, label_text, (x, y - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[label_id].tolist(), 1)
                
                # Highlight the 2 largest components that will be used
                valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= 40]
                if valid_contours:
                    sorted_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:2]
                    
                    # Find which components correspond to these contours
                    for idx, cnt in enumerate(sorted_contours):
                        # Get a point inside the contour to find its label
                        M = cv2.moments(cnt)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            if 0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1]:
                                label_id = labels[cy, cx]
                                if label_id > 0:
                                    # Draw thick border around selected components
                                    x = int(stats[label_id, 0])  # left
                                    y = int(stats[label_id, 1])  # top
                                    w = int(stats[label_id, 2])  # width
                                    h = int(stats[label_id, 3])  # height
                                    cv2.rectangle(stats_img, (x, y), (x + w, y + h), (255, 255, 255), 3)
                                    cv2.putText(stats_img, f"USED #{idx+1}", (x, y + h + 15),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # Add summary text
                cv2.putText(stats_img, f"Total Components: {num_labels - 1}", (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(stats_img, f"Valid (area>=40): {len(valid_contours)}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Scale up for visibility
                scale = 2
                stats_scaled = cv2.resize(stats_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                show_image(f'ROI {i} Connected Components', stats_scaled)
            
            # Initialize result with defaults
            four_vertex_result = {
                'corners': None,
                'tl': None, 'tr': None, 'bl': None, 'br': None,
            }
            valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= 40]
            
            if not valid_contours:
                print(f"\n  [ROI {i}] No valid contours (area >= 10)")
                continue
            
            # Sort by area (largest first) and take only the 2 largest
            valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:2]
            
            # Combine the two largest contours
            all_points = np.vstack(valid_contours)
            
            # Apply convex hull - wraps around all points, bridging gaps
            hull = cv2.convexHull(all_points)
            
            # Approximate the polygon on the HULL (not the raw contour)
            perimeter = cv2.arcLength(hull, True)
            if perimeter == 0:
                print(f"\n  [ROI {i}] Zero perimeter hull")
                continue
            
            # Try multiple epsilon values if 4% doesn't work
            epsilons = [0.04, 0.06, 0.08, 0.10]  # Try progressively looser approximations
            approx = None
            
            for eps in epsilons:
                approx = cv2.approxPolyDP(hull, eps * perimeter, True)
                if len(approx) == 4:
                    break
            
            if len(approx) != 4:
                print(f"\n  [ROI {i}] Found {len(approx)} vertices (need 4), perimeter={perimeter:.1f}")
                # Still show visualization even if not 4 vertices
                if PREVIEW_MODE:
                    otsu_display = cv2.cvtColor(otsu_thresh, cv2.COLOR_GRAY2BGR)
                    cv2.putText(otsu_display, f"Otsu Threshold: {int(threshold_value)}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.drawContours(otsu_display, contours, -1, (0, 255, 0), 2)
                    cv2.drawContours(otsu_display, [hull], 0, (255, 255, 0), 1)
                    cv2.putText(otsu_display, f"Found {len(approx)} vertices (need 4)", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    scale = 2
                    otsu_scaled = cv2.resize(otsu_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                    show_image(f'ROI {i} Otsu Threshold', otsu_scaled)
                continue
            
            # We have 4 vertices - process them
            # Reshape to (4, 2) - these are ROI-local coordinates
            box_roi_local = approx.reshape(-1, 2)
            
            # Identify corners by position (using ROI-local coords)
            corner_ids = identify_corners(box_roi_local)
            if corner_ids is None:
                print(f"\n  [ROI {i}] Failed to identify corners from 4 vertices")
                continue
            
            four_vertex_result['tl'] = corner_ids['tl']
            four_vertex_result['tr'] = corner_ids['tr']
            four_vertex_result['bl'] = corner_ids['bl']
            four_vertex_result['br'] = corner_ids['br']
            four_vertex_result['corners'] = box_roi_local
            
            # Visualization (only in preview mode)
            if PREVIEW_MODE:
                otsu_display = cv2.cvtColor(otsu_thresh, cv2.COLOR_GRAY2BGR)
                cv2.putText(otsu_display, f"Otsu Threshold: {int(threshold_value)}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.drawContours(otsu_display, contours, -1, (0, 255, 0), 2)
                cv2.drawContours(otsu_display, [hull], 0, (255, 255, 0), 1)
                
                box = box_roi_local.astype(int)
                cv2.drawContours(otsu_display, [box], 0, (0, 0, 255), 2)
                
                for pt in box:
                    cv2.circle(otsu_display, tuple(pt), 5, (255, 0, 255), -1)
                
                cv2.putText(otsu_display, "4 vertices found!", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                scale = 2
                otsu_scaled = cv2.resize(otsu_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                show_image(f'ROI {i} Otsu Threshold', otsu_scaled)
            
            # Skip if we didn't find 4 vertices
            if four_vertex_result['corners'] is None:
                continue
            
            # Use the 4-vertex result (replacing Shi-Tomasi)
            shi_tomasi_result = four_vertex_result

            # PnP pose estimation
            pose_result = None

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
                    print(f"  ROI: x1={x1}, y1={y1}, size={x2 - x1}x{y2 - y1}")
                    print(f"  ROI-local corners: tl={tl}, br={br}")

                    # Get camera matrix (for full frame resolution)
                    camera_matrix = get_camera_matrix(width, height)
                    # Fisheye distortion coefficients (k1, k2, k3, k4)
                    fisheye_dist_coeffs = np.zeros((4, 1), dtype=np.float64)

                    print(
                        f"  Camera matrix: f={camera_matrix[0, 0]:.0f}, cx={camera_matrix[0, 2]:.0f}, cy={camera_matrix[1, 2]:.0f}")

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




            total_rois_passed += 1

            # Store ROI data
            roi_data_list.append({
                'index': i,
                'roi': roi,
                'det': det,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'shi_tomasi': shi_tomasi_result,
                'pose_result': pose_result
            })

            # Collect PnP data if available
            if pose_result is not None and pose_result.get('tvec') is not None:
                frame_pnp_data.append({
                    'detection_index': i,
                    'tvec': pose_result['tvec'].flatten().tolist(),
                    'distance': float(pose_result['distance'])
                })

                # Calculate center and bounding box from corners
                tl = shi_tomasi_result['tl']
                tr = shi_tomasi_result['tr']
                bl = shi_tomasi_result['bl']
                br = shi_tomasi_result['br']
                
                # Center is average of all 4 corners
                corners_x = [tl[0], tr[0], bl[0], br[0]]
                corners_y = [tl[1], tr[1], bl[1], br[1]]
                mid_x_roi = sum(corners_x) / 4
                mid_y_roi = sum(corners_y) / 4
                mid_x_full = int(x1 + mid_x_roi)
                mid_y_full = int(y1 + mid_y_roi)
                
                # Bounding box from corner extents
                box_x = int(min(corners_x))
                box_y = int(min(corners_y))
                box_w = int(max(corners_x) - min(corners_x))
                box_h = int(max(corners_y) - min(corners_y))

                # Create Detection object
                det = Detection(
                    x=x1 + box_x,
                    y=y1 + box_y,
                    w=box_w,
                    h=box_h,
                    method=DetectionMethod.CLASSICAL_CV,
                    keypoint=Keypoint(x=float(mid_x_full), y=float(mid_y_full)),
                )

                # Convert to dict and add extra fields
                full_det = det.to_dict()
                full_det["center_x"] = mid_x_full
                full_det["center_y"] = mid_y_full

                # Add PnP pose data if available
                if pose_result is not None and pose_result.get('tvec') is not None:
                    full_det["pnp_tvec"] = pose_result['tvec'].flatten().tolist()
                    full_det["pnp_distance"] = float(pose_result['distance'])
                    # Also store the corner pixels used for PnP
                    pnp_corners = pose_result.get('corners')
                    if pnp_corners is not None:
                        full_det["pnp_corners"] = pnp_corners.tolist()

                frame_refined_detections.append(full_det)

        if roi_data_list:
            frames_with_valid_detections += 1
            print(f"\n  >> Found {len(roi_data_list)} valid ROI(s) out of {len(detections)}! "
                  f"(Total valid frames: {frames_with_valid_detections})")
        else:
            print(f"\n  >> {len(detections)} ROI(s) - ALL REJECTED")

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
                frame_number, frame_idx, len(all_detections), len(detections)
            )

            # Handle keyboard input
            quit_requested = _handle_second_pass_keyboard(
                roi_data_list, refined_detections, output_path,
                frame_number, frame_idx, len(all_detections), len(detections),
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
    print(
        f"ROIs passing line check: {total_rois_passed} ({100 * total_rois_passed / max(1, total_rois_processed):.1f}%)")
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
                                    frame_number, frame_idx, total_frames, num_detections):
    """Show visualization for second pass - traditional CV detections."""
    # Start with clean frame
    display = frame.copy()
    
    # Draw refined detections
    for det in refined_detections:
        x, y, w, h = det.get('x', 0), det.get('y', 0), det.get('w', 0), det.get('h', 0)
        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw center point
        cx = det.get('center_x', x + w // 2)
        cy = det.get('center_y', y + h // 2)
        cv2.circle(display, (int(cx), int(cy)), 5, (0, 0, 255), -1)
    
    # Add info overlay
    info_text = f"Frame {frame_number} | Detections: {len(refined_detections)}"
    cv2.putText(display, info_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Add legend
    legend_y = 60
    cv2.putText(display, "Green box = Detection", (10, legend_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(display, "Red dot = Center", (10, legend_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    show_image('Detection View', display)
    
    # Also show zoomed ROI if there are detections
    if roi_data_list:
        roi_data = roi_data_list[0]  # Show first ROI
        roi = roi_data['roi']
        shi_tomasi = roi_data['shi_tomasi']
        
        roi_display = roi.copy()
        
        # Draw Shi-Tomasi corners if found
        tl = shi_tomasi.get('tl')
        tr = shi_tomasi.get('tr')
        bl = shi_tomasi.get('bl')
        br = shi_tomasi.get('br')
        
        if all(c is not None for c in [tl, tr, bl, br]):
            pts = [tl, tr, br, bl]
            for j in range(4):
                p1 = (int(pts[j][0]), int(pts[j][1]))
                p2 = (int(pts[(j+1) % 4][0]), int(pts[(j+1) % 4][1]))
                cv2.line(roi_display, p1, p2, (0, 255, 0), 2)
                cv2.circle(roi_display, p1, 4, (0, 255, 0), -1)
            
            cx = int(sum(p[0] for p in pts) / 4)
            cy = int(sum(p[1] for p in pts) / 4)
            cv2.circle(roi_display, (cx, cy), 5, (0, 0, 255), -1)
        
        # Scale up for visibility
        scale = 4
        roi_scaled = cv2.resize(roi_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        roi_data['roi_scaled'] = roi_scaled
        
        show_image('ROI Detail', roi_scaled)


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

    show_image(f'ROI {i + 1}', combined)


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
                # Just show the ROI scaled image
                if 'roi_scaled' in rd:
                    show_image(f'ROI {rd["index"] + 1}', rd['roi_scaled'])

            if frame is not None:
                frame_copy = frame.copy()

                # Draw refined detections
                for rd_det in frame_refined_detections or []:
                    draw_refined_detection(frame_copy, rd_det)

                cv2.putText(frame_copy, f"Frame: {frame_number} ({frame_idx + 1}/{total_frames}) | "
                                        f"Original: {num_detections} | Refined: {len(frame_refined_detections or [])}",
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
            cv2.destroyWindow(f'ROI {i + 1}')
            cv2.destroyWindow(f'ROI {i + 1} Corners')
            cv2.destroyWindow(f'ROI {i + 1} Binary')
        except:
            pass

    return False
