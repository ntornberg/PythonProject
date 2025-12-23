# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

import json

import av
import cv2
import numpy as np

from detection_utils import (
    process_frame, draw_detections, get_params_from_trackbars,
    create_trackbars, show_all_visualizations,
    process_frame_second_pass, draw_detections_second_pass
)
from video_utils import (
    batch_extract_frames
)

# ============== RUN MODE ==============
# Options: 'first', 'second', 'both'
RUN_MODE = 'second'
# ======================================

# ============== PREVIEW MODE ==============
# Set to False to skip all preview windows and debug displays for faster processing
PREVIEW_MODE = True
# ==========================================

# Setup Video Source
video_path = r"C:\Users\koala\Downloads\100GOPRO\100GOPRO\GX010007.MP4"
detections_path = r"C:\Users\koala\PycharmProjects\PythonProject\detections.json"
refined_path = r"C:\Users\koala\PycharmProjects\PythonProject\refined_detections.json"
telemetry_path = r"C:\Users\koala\PycharmProjects\PythonProject\c1a3188d-6d47-46c9-a32d-03b61d8feac9_telemetry.json"


def load_valid_gps_frames():
    """Load telemetry and return a set of frame numbers that have GPS data.
    Only these exact frame numbers should be processed for detection."""
    with open(telemetry_path, 'r') as f:
        telemetry = json.load(f)['computed_telemetry']

    # Build set of exact frame numbers from telemetry (these are the GPS frames)
    valid_frames = set()
    for entry in telemetry:
        lat = entry.get('latitude')
        lon = entry.get('longitude')
        heading = entry.get('heading')
        if lat and lon and lat != 0 and lon != 0:
            valid_frames.add(entry['frame_number'])

    return valid_frames


# Default params when not in preview mode - defined once to avoid repeated dict creation
_DEFAULT_FIRST_PASS_PARAMS = {
    'blur': 5,
    'thresh': 127,
    'min_area': 100,
    'max_area': 5000,
    'min_vertices': 4,
    'max_vertices': 8
}


def run_first_pass():
    """First pass - scan video at lower resolution to find candidate detections.
    Only processes frames that have GPS data in the telemetry.
    Uses PyAV batch extraction for ~10-50x faster sequential decoding."""
    all_detections = []

    # Load valid GPS frames - ONLY these exact frames will be processed
    valid_gps_frames = load_valid_gps_frames()
    gps_frames_sorted = sorted(valid_gps_frames)
    print(f"Loaded {len(gps_frames_sorted)} GPS frames from telemetry")

    # Create tuning window only if preview mode is enabled
    if PREVIEW_MODE:
        create_trackbars('Tuning')

    # Get video info for FPS calculation
    from video_utils import get_video_info
    video_info = get_video_info(video_path)
    fps = video_info['fps']
    if fps == 0: fps = 30

    # Calculate the target frame (start time)
    start_frame = int((2 * 60 + 30) * fps)

    # Filter GPS frames to only those after the start time, with skip
    frame_skip = 3  # Process every Nth GPS frame
    gps_frames_after_start = [f for f in gps_frames_sorted if f >= start_frame]
    gps_frames_to_process = gps_frames_after_start[::frame_skip]

    print(f"GPS frames after start time: {len(gps_frames_after_start)}")
    print(f"GPS frames to process (with skip={frame_skip}): {len(gps_frames_to_process)}")

    print("=== FIRST PASS ===")
    print(f"Processing ONLY GPS frames (every {frame_skip}th)")
    if PREVIEW_MODE:
        print("Controls: 'q' = quit, 'p' = pause")

    # === BATCH FRAME EXTRACTION (MAJOR SPEEDUP) ===
    # Use PyAV sequential decoding instead of cv2 random seeking
    # scale_factor=0.5 extracts at half resolution for faster processing
    target_scale = 0.5  # Process at half resolution for speed
    print(f"\nBatch extracting {len(gps_frames_to_process)} frames at {target_scale:.0%} resolution...")
    frames_cache, (cache_w, cache_h) = batch_extract_frames(
        video_path, 
        gps_frames_to_process, 
        scale_factor=target_scale
    )
    print(f"Extracted {len(frames_cache)} frames ({cache_w}x{cache_h})")
    
    # Compute scale factors once (for scaling detections back to original resolution)
    orig_w, orig_h = video_info['width'], video_info['height']
    scale_x = orig_w / cache_w
    scale_y = orig_h / cache_h
    print(f"Original: {orig_w}x{orig_h}, Cached: {cache_w}x{cache_h}")
    print(f"Scale factors: X={scale_x:.4f}, Y={scale_y:.4f}")

    # Pre-select params function based on mode
    if PREVIEW_MODE:
        get_params = lambda: get_params_from_trackbars('Tuning')
    else:
        get_params = lambda: _DEFAULT_FIRST_PASS_PARAMS

    frames_processed = 0
    quit_requested = False

    for frame_number in gps_frames_to_process:
        # Get frame from cache (already extracted!)
        frame = frames_cache.get(frame_number)
        if frame is None:
            print(f"Could not get frame {frame_number} from cache")
            continue

        frames_processed += 1

        # Get params and process (frame is already at reduced resolution)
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
                print(f"\rProcessed {frames_processed}/{len(gps_frames_to_process)} frames, {len(all_detections)} with detections...", end='', flush=True)

        # Only show preview if PREVIEW_MODE is enabled
        if PREVIEW_MODE:
            display = draw_detections(frame, result)
            cv2.putText(display, f"GPS Frame: {frame_number} | Processed: {frames_processed} | Detections: {len(result['detections'])}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Draw detection details on the frame
            for det_idx, det in enumerate(result['detections']):
                x, y, w, h = det['x'], det['y'], det['w'], det['h']
                area = det['area']
                vertices = det['vertices']
                circularity = det.get('circularity', 0)
                extent = det.get('extent', 0)
                solidity = det.get('solidity', 0)
                aspect_ratio = float(w) / h if h > 0 else 0

                info_x = x + w + 5
                info_y = y

                cv2.rectangle(display, (info_x, info_y), (info_x + 150, info_y + 105), (0, 0, 0), -1)
                cv2.rectangle(display, (info_x, info_y), (info_x + 150, info_y + 105), (0, 255, 0), 1)

                cv2.putText(display, f"#{det_idx+1} V:{vertices}", (info_x + 5, info_y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.putText(display, f"Area: {area}", (info_x + 5, info_y + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(display, f"Size: {w}x{h}", (info_x + 5, info_y + 45),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(display, f"AR: {aspect_ratio:.2f}", (info_x + 5, info_y + 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(display, f"Extent: {extent:.2f}", (info_x + 5, info_y + 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(display, f"Solidity: {solidity:.2f}", (info_x + 5, info_y + 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            cv2.imshow('Detection Feed', display)
            show_all_visualizations(result, frame)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                quit_requested = True
                break
            elif key == ord('p'):
                cv2.waitKey(-1)

    if PREVIEW_MODE:
        cv2.destroyAllWindows()

    # Save detections
    print()  # Newline after progress
    with open(detections_path, 'w') as f:
        json.dump({
            "video_path": video_path,
            "total_frames_with_detections": len(all_detections),
            "detections": all_detections
        }, f, indent=2)
    print(f"First pass complete! Detections saved to {detections_path}")
    print(f"Total GPS frames processed: {frames_processed}")
    print(f"Total frames with detections: {len(all_detections)}")

    return all_detections



def get_opencv_frame(video_path, target_idx):
    container = av.open(video_path)
    stream = container.streams.video[0]

    # Fast seek using the timestamp logic
    fps = stream.average_rate
    target_timestamp = int(target_idx / fps / stream.time_base)
    container.seek(target_timestamp, stream=stream, backward=True, any_frame=False)

    for decoded_frame in container.decode(video=0):
        current_idx = int(decoded_frame.pts * stream.time_base * fps)
        if current_idx < target_idx:
            continue

        if current_idx == target_idx:
            # --- THE CRITICAL STEP ---
            # Convert PyAV decoded_frame directly to a BGR NumPy array for OpenCV
            cv2_image = decoded_frame.to_ndarray(format='bgr24')

            container.close()
            return cv2_image

    container.close()
    return None
def run_second_pass(first_pass_detections=None):
    """Second pass - process detected areas at full resolution.
    Only processes frames that have GPS data in the telemetry."""

    # Load detections from file if not provided
    if first_pass_detections is None:
        with open(detections_path, 'r') as f:
            data = json.load(f)
        all_detections = data['detections']
    else:
        all_detections = first_pass_detections

    # Load valid GPS frames - ONLY exact GPS frames are valid
    valid_gps_frames = load_valid_gps_frames()
    print(f"Loaded {len(valid_gps_frames)} GPS frames from telemetry")

    print(f"\n=== SECOND PASS ===")
    print(f"Input: {len(all_detections)} frames with detections")
    print("Only processing frames that are exact GPS frames")
    print("Controls: any key = next, 'q' = quit, 's' = save, 'v' = toggle viz")

    container = av.open(video_path)
    # Get video properties
    stream = container.streams.video[0]

    # Equivalent to cv2.CAP_PROP_FRAME_WIDTH / HEIGHT
    width = stream.width
    height = stream.height

    fps = float(stream.average_rate)

    # Equivalent to cv2.CAP_PROP_FRAME_COUNT
    # Note: This is an estimate based on container metadata
    total_frames_in_video = stream.frames
    container.close()

    # Create tuning window with additional controls only if preview mode is enabled
    if PREVIEW_MODE:
        create_trackbars('Tuning')
        def nothing(x): pass
        cv2.createTrackbar('Padding', 'Tuning', 50, 200, nothing)
        cv2.createTrackbar('MinLineLen', 'Tuning', 20, 200, nothing)
        cv2.createTrackbar('MergeGap', 'Tuning', 15, 100, nothing)  # Distance threshold for merging similar lines
        # Note: HoughThresh and MaxLineGap removed - using LSD instead of HoughLinesP

    refined_detections = []

    # === BATCH FRAME EXTRACTION ===
    # Only process detections that are on exact GPS frames
    frames_to_process = []
    frames_skipped_no_gps = 0
    frame_skip = 2  # Process every Nth detection

    for frame_idx, frame_data in enumerate(all_detections):
        if frame_idx % frame_skip != 0:
            continue  # Skip for speed

        frame_number = frame_data['frame_number']
        # ONLY process if this is an exact GPS frame
        if frame_number not in valid_gps_frames:
            frames_skipped_no_gps += 1
            continue

        frames_to_process.append((frame_idx, frame_data))

    print(f"Frames to process: {len(frames_to_process)}, skipped (not GPS frame): {frames_skipped_no_gps}")

    # Get all frame numbers we need
    frame_numbers = [fd['frame_number'] for _, fd in frames_to_process]

    print(f"Batch extracting {len(frame_numbers)} frames...")
    # Use full resolution for second pass (scale_factor=1.0)
    # For faster processing, you can set scale_factor=0.5 for half resolution
    frames_cache, (cached_width, cached_height) = batch_extract_frames(video_path, frame_numbers, scale_factor=1.0)
    print(f"Extracted {len(frames_cache)} frames into cache ({cached_width}x{cached_height})")

    # Update dimensions if we're using scaled frames
    width, height = cached_width, cached_height

    show_viz = PREVIEW_MODE  # Start with PREVIEW_MODE setting

    # Progress tracking
    total_frames = len(frames_to_process)
    frames_with_valid_detections = 0
    total_rois_processed = 0
    total_rois_passed = 0

    for frame_idx, frame_data in frames_to_process:
        frame_number = frame_data['frame_number']
        detections = frame_data['detections']

        # Show progress
        print(f"\rProcessing frame {frame_idx+1}/{len(all_detections)} (frame #{frame_number}) - {len(detections)} ROIs...", end='', flush=True)

        # Get frame from cache
        frame = frames_cache.get(frame_number)
        if frame is None:
            print(f"\nWARNING: Frame {frame_number} not in cache, skipping...")
            continue

        # Debug: Print frame dimensions and first detection coordinates once per run
        if frame_idx == 0 and detections:
            det0 = detections[0]
            print(f"\n[DEBUG] Frame dimensions: {frame.shape[1]}x{frame.shape[0]}")
            print(f"[DEBUG] First detection from JSON: x={det0['x']}, y={det0['y']}, w={det0['w']}, h={det0['h']}")
            print(f"[DEBUG] Detection center: ({det0['x'] + det0['w']//2}, {det0['y'] + det0['h']//2})")

        frame_refined_detections = []
        padding = cv2.getTrackbarPos('Padding', 'Tuning')

        # Store ROI data for display later (only if we have valid detections)
        roi_data_list = []
        frame_rois_passed = 0

        # FIRST PASS: Process all ROIs and check for 4-vertex detections
        for i, det in enumerate(detections):
            total_rois_processed += 1
            x, y, w, h = det['x'], det['y'], det['w'], det['h']

            # Extract ROI with padding, expanded 15% towards top-right
            # Expand right by 15% of width
            extra_right = int(w * 0.15)
            # Expand up by 15% of height
            extra_top = int(h * 0.15)

            x1 = max(0, x - padding)
            y1 = max(0, y - padding - extra_top)  # Expand upward
            x2 = min(width, x + w + padding + extra_right)  # Expand to the right
            y2 = min(height, y + h + padding)

            roi = frame[y1:y2, x1:x2].copy()
            if roi.size == 0:
                continue

            # Process ROI with lenient second pass function (no extent filtering)
            params = get_params_from_trackbars('Tuning')
            result = process_frame_second_pass(roi, params)

            if not result['detections']:
                continue

            # === SHI-TOMASI CORNER DETECTION FOR X-PATTERN ===
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi

            # Detect exactly 5 corners (4 corners + 1 center intersection)
            corners = cv2.goodFeaturesToTrack(gray_roi, maxCorners=5, qualityLevel=0.1, minDistance=10)

            # Initialize detection results
            shi_tomasi_result = {
                'corners': corners,
                'has_5_corners': False,
                'tl': None, 'tr': None, 'bl': None, 'br': None, 'mid': None,
                'sides_parallel': False,
                'diagonals_intersect_at_mid': False,
                'is_valid_x_pattern': False,
                'parallel_diff_tb': None,  # top-bottom parallel difference
                'parallel_diff_lr': None,  # left-right parallel difference
                'diag_intersection': None,
                'diag_to_mid_dist': None
            }

            if corners is not None and len(corners) == 5:
                pts = corners.reshape(-1, 2)

                # Identify corners by position
                sums = pts[:, 0] + pts[:, 1]
                diffs = pts[:, 0] - pts[:, 1]

                tl_idx = int(np.argmin(sums))   # top-left: smallest x+y
                br_idx = int(np.argmax(sums))   # bottom-right: largest x+y
                tr_idx = int(np.argmax(diffs))  # top-right: largest x-y
                bl_idx = int(np.argmin(diffs))  # bottom-left: smallest x-y

                # Middle point is the remaining one
                all_indices = {0, 1, 2, 3, 4}
                corner_indices = {tl_idx, br_idx, tr_idx, bl_idx}
                remaining = all_indices - corner_indices

                # Only proceed if all 4 corner indices are unique (leaving exactly 1 for mid)
                if len(remaining) == 1:
                    mid_idx = remaining.pop()

                    shi_tomasi_result['has_5_corners'] = True

                    tl = pts[tl_idx]
                    tr = pts[tr_idx]
                    bl = pts[bl_idx]
                    br = pts[br_idx]
                    mid = pts[mid_idx]

                    shi_tomasi_result['tl'] = tl
                    shi_tomasi_result['tr'] = tr
                    shi_tomasi_result['bl'] = bl
                    shi_tomasi_result['br'] = br
                    shi_tomasi_result['mid'] = mid

                    # Check if opposite sides are parallel
                    # For a proper parallelogram/rectangle, opposite sides must be parallel

                    # Top edge (tl -> tr) vs Bottom edge (bl -> br)
                    top_angle = np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0]))
                    bottom_angle = np.degrees(np.arctan2(br[1] - bl[1], br[0] - bl[0]))
                    parallel_diff_tb = abs(top_angle - bottom_angle)
                    if parallel_diff_tb > 90:
                        parallel_diff_tb = 180 - parallel_diff_tb
                    shi_tomasi_result['parallel_diff_tb'] = parallel_diff_tb

                    # Left edge (tl -> bl) vs Right edge (tr -> br)
                    left_angle = np.degrees(np.arctan2(bl[1] - tl[1], bl[0] - tl[0]))
                    right_angle = np.degrees(np.arctan2(br[1] - tr[1], br[0] - tr[0]))
                    parallel_diff_lr = abs(left_angle - right_angle)
                    if parallel_diff_lr > 90:
                        parallel_diff_lr = 180 - parallel_diff_lr
                    shi_tomasi_result['parallel_diff_lr'] = parallel_diff_lr

                    # Both pairs of opposite sides must be parallel (< 20 degrees difference)
                    parallel_thresh = 5
                    shi_tomasi_result['sides_parallel'] = (
                        parallel_diff_tb < parallel_thresh and
                        parallel_diff_lr < parallel_thresh
                    )

                    # Check if diagonals (tl-br and tr-bl) intersect near the mid point
                    # Line 1: tl to br
                    # Line 2: tr to bl
                    def line_intersection(p1, p2, p3, p4):
                        """Find intersection of line p1-p2 and line p3-p4"""
                        x1, y1 = p1
                        x2, y2 = p2
                        x3, y3 = p3
                        x4, y4 = p4

                        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                        if abs(denom) < 1e-10:
                            return None

                        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

                        ix = x1 + t * (x2 - x1)
                        iy = y1 + t * (y2 - y1)
                        return (ix, iy)

                    diag_intersection = line_intersection(tl, br, tr, bl)
                    shi_tomasi_result['diag_intersection'] = diag_intersection

                    if diag_intersection is not None:
                        # Calculate distance from intersection to detected mid point
                        diag_to_mid_dist = np.sqrt((diag_intersection[0] - mid[0])**2 + (diag_intersection[1] - mid[1])**2)
                        shi_tomasi_result['diag_to_mid_dist'] = diag_to_mid_dist

                        # Intersection should be close to mid point (within 15 pixels)
                        mid_thresh = 15
                        shi_tomasi_result['diagonals_intersect_at_mid'] = diag_to_mid_dist < mid_thresh

                    # Valid X pattern if sides are parallel AND diagonals intersect at mid
                    shi_tomasi_result['is_valid_x_pattern'] = (
                        shi_tomasi_result['sides_parallel'] and
                        shi_tomasi_result['diagonals_intersect_at_mid']
                    )

            # Check for 4-vertex detections AND valid X pattern from corners
            has_4vertex = any(rd['vertices'] == 4 for rd in result['detections'])
            has_valid_pattern = shi_tomasi_result['is_valid_x_pattern']

            # Determine rejection reason
            rejection_reason = None
            if not result['detections']:
                rejection_reason = "No contours detected"
            elif not has_4vertex:
                rejection_reason = f"No 4-vertex shapes (best: {max([rd['vertices'] for rd in result['detections']])}V)"
            elif not shi_tomasi_result['has_5_corners']:
                rejection_reason = f"Need 5 corners, found {len(corners) if corners is not None else 0}"
            elif not shi_tomasi_result['sides_parallel']:
                rejection_reason = f"Sides not parallel (TB:{shi_tomasi_result['parallel_diff_tb']:.1f}° LR:{shi_tomasi_result['parallel_diff_lr']:.1f}°)"
            elif not shi_tomasi_result['diagonals_intersect_at_mid']:
                rejection_reason = f"Diagonals don't meet at mid (dist:{shi_tomasi_result['diag_to_mid_dist']:.1f}px)"

            # Store ALL ROIs for visualization (passed or rejected)
            roi_data_list.append({
                'index': i,
                'roi': roi,
                'result': result,
                'det': det,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                # Shi-Tomasi corner detection results
                'shi_tomasi': shi_tomasi_result,
                'has_valid_pattern': has_valid_pattern,
                'has_4vertex': has_4vertex,
                'passed': has_4vertex and has_valid_pattern,
                'rejection_reason': rejection_reason
            })

            # Only count as passed if it meets criteria
            if has_4vertex and has_valid_pattern:
                frame_rois_passed += 1
                total_rois_passed += 1

            # Collect refined detections - ONLY if both 4-vertex AND valid pattern
            if has_4vertex and has_valid_pattern:
                for rd in result['detections']:
                    vertices = rd['vertices']
                    if vertices != 4:
                        continue

                    aspect_ratio = float(rd['w']) / rd['h'] if rd['h'] > 0 else 0
                    extent = rd.get('extent', float(rd['area']) / (rd['w'] * rd['h']) if (rd['w'] * rd['h']) > 0 else 0)
                    solidity = rd.get('solidity', 0)

                    # Get Shi-Tomasi midpoint in full frame coordinates
                    shi_mid = shi_tomasi_result.get('mid')
                    if shi_mid is not None:
                        # Convert ROI-local midpoint to full frame coordinates
                        mid_x_full = int(x1 + shi_mid[0])
                        mid_y_full = int(y1 + shi_mid[1])
                    else:
                        # Fallback to center of detection box
                        mid_x_full = x1 + rd['x'] + rd['w'] // 2
                        mid_y_full = y1 + rd['y'] + rd['h'] // 2

                    full_det = {
                        "x": x1 + rd['x'],
                        "y": y1 + rd['y'],
                        "w": rd['w'],
                        "h": rd['h'],
                        "area": rd['area'],
                        "vertices": vertices,
                        "circularity": rd['circularity'],
                        "aspect_ratio": round(aspect_ratio, 3),
                        "extent": round(extent, 3),
                        "solidity": round(solidity, 3),
                        # Shi-Tomasi midpoint (X intersection) in full frame coordinates
                        "center_x": mid_x_full,
                        "center_y": mid_y_full
                    }
                    frame_refined_detections.append(full_det)

        # Skip frames with no ROIs at all
        if not roi_data_list:
            continue

        # Count passed ROIs for this frame
        passed_rois = [r for r in roi_data_list if r['passed']]

        # Only count as valid frame if at least one ROI passed
        if passed_rois:
            frames_with_valid_detections += 1
            print(f"\n  >> Found {len(passed_rois)} valid ROI(s) out of {len(roi_data_list)}! (Total valid frames: {frames_with_valid_detections})")
        else:
            print(f"\n  >> {len(roi_data_list)} ROI(s) - ALL REJECTED")

        # Store refined detections - ONLY if there are actual detections
        if frame_refined_detections:
            refined_detections.append({
                "frame_number": frame_number,
                "detections": frame_refined_detections
            })

        # SECOND PASS: Now show windows only for valid detections
        if show_viz:
            for roi_data in roi_data_list:
                i = roi_data['index']
                roi = roi_data['roi']
                result = roi_data['result']
                det = roi_data['det']
                x1, y1, x2, y2 = roi_data['x1'], roi_data['y1'], roi_data['x2'], roi_data['y2']
                x, y, w, h = det['x'], det['y'], det['w'], det['h']

                # Get Shi-Tomasi results
                shi_tomasi = roi_data.get('shi_tomasi', {})

                # Draw ROI visualizations with color-coded candidates
                roi_display = draw_detections_second_pass(roi, result, show_rejected=True)

                # Create Shi-Tomasi corner visualization
                corner_display = roi.copy()

                if shi_tomasi.get('has_5_corners'):
                    tl = shi_tomasi['tl']
                    tr = shi_tomasi['tr']
                    bl = shi_tomasi['bl']
                    br = shi_tomasi['br']
                    mid = shi_tomasi['mid']

                    # Draw the 4 corner points
                    cv2.circle(corner_display, (int(tl[0]), int(tl[1])), 6, (0, 0, 255), -1)  # Red - TL
                    cv2.putText(corner_display, "TL", (int(tl[0])+8, int(tl[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

                    cv2.circle(corner_display, (int(tr[0]), int(tr[1])), 6, (0, 255, 0), -1)  # Green - TR
                    cv2.putText(corner_display, "TR", (int(tr[0])+8, int(tr[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                    cv2.circle(corner_display, (int(bl[0]), int(bl[1])), 6, (255, 0, 0), -1)  # Blue - BL
                    cv2.putText(corner_display, "BL", (int(bl[0])+8, int(bl[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

                    cv2.circle(corner_display, (int(br[0]), int(br[1])), 6, (255, 0, 255), -1)  # Magenta - BR
                    cv2.putText(corner_display, "BR", (int(br[0])+8, int(br[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

                    cv2.circle(corner_display, (int(mid[0]), int(mid[1])), 6, (0, 255, 255), -1)  # Yellow - MID
                    cv2.putText(corner_display, "MID", (int(mid[0])+8, int(mid[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

                    # Draw edges - color based on parallel check
                    sides_parallel = shi_tomasi.get('sides_parallel', False)
                    edge_color = (0, 255, 0) if sides_parallel else (0, 0, 255)

                    # Top edge (TL -> TR)
                    cv2.line(corner_display, (int(tl[0]), int(tl[1])), (int(tr[0]), int(tr[1])), edge_color, 2)
                    # Bottom edge (BL -> BR)
                    cv2.line(corner_display, (int(bl[0]), int(bl[1])), (int(br[0]), int(br[1])), edge_color, 2)
                    # Left edge (TL -> BL)
                    cv2.line(corner_display, (int(tl[0]), int(tl[1])), (int(bl[0]), int(bl[1])), edge_color, 2)
                    # Right edge (TR -> BR)
                    cv2.line(corner_display, (int(tr[0]), int(tr[1])), (int(br[0]), int(br[1])), edge_color, 2)

                    # Draw diagonals
                    diag_intersect = shi_tomasi.get('diagonals_intersect_at_mid', False)
                    diag_color = (0, 255, 0) if diag_intersect else (0, 165, 255)

                    # Diagonal TL -> BR
                    cv2.line(corner_display, (int(tl[0]), int(tl[1])), (int(br[0]), int(br[1])), diag_color, 1)
                    # Diagonal TR -> BL
                    cv2.line(corner_display, (int(tr[0]), int(tr[1])), (int(bl[0]), int(bl[1])), diag_color, 1)

                    # Draw computed intersection point if available
                    diag_inter = shi_tomasi.get('diag_intersection')
                    if diag_inter:
                        cv2.circle(corner_display, (int(diag_inter[0]), int(diag_inter[1])), 4, (255, 255, 255), -1)

                    # Add text info
                    y_text = 15
                    parallel_diff_tb = shi_tomasi.get('parallel_diff_tb', 0)
                    parallel_diff_lr = shi_tomasi.get('parallel_diff_lr', 0)
                    diag_to_mid = shi_tomasi.get('diag_to_mid_dist', 0)

                    cv2.putText(corner_display, f"TB parallel: {parallel_diff_tb:.1f}deg", (5, y_text),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if parallel_diff_tb < 20 else (0, 0, 255), 1)
                    y_text += 15
                    cv2.putText(corner_display, f"LR parallel: {parallel_diff_lr:.1f}deg", (5, y_text),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if parallel_diff_lr < 20 else (0, 0, 255), 1)
                    y_text += 15
                    cv2.putText(corner_display, f"Diag->Mid: {diag_to_mid:.1f}px", (5, y_text),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if diag_to_mid < 15 else (0, 165, 255), 1)
                    y_text += 15

                    is_valid = shi_tomasi.get('is_valid_x_pattern', False)
                    cv2.putText(corner_display, f"Valid: {'YES' if is_valid else 'NO'}", (5, y_text),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if is_valid else (0, 0, 255), 1)
                else:
                    corners = shi_tomasi.get('corners')
                    num_corners = len(corners) if corners is not None else 0
                    cv2.putText(corner_display, f"Corners: {num_corners}/5", (5, 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                    # Draw whatever corners were found
                    if corners is not None:
                        for corner in corners:
                            cx, cy = corner.ravel()
                            cv2.circle(corner_display, (int(cx), int(cy)), 4, (0, 0, 255), -1)

                # Draw accepted 4-vertex detection in bright green
                for rd in result['detections']:
                    if rd['vertices'] == 4:
                        rx, ry, rw, rh = rd['x'], rd['y'], rd['w'], rd['h']
                        cv2.rectangle(roi_display, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)

                scale = 4
                roi_scaled = cv2.resize(roi_display, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_NEAREST)
                corner_scaled = cv2.resize(corner_display, None, fx=scale, fy=scale,
                                          interpolation=cv2.INTER_NEAREST)

                # Create metrics side panel
                panel_width = 300
                shi_tomasi = roi_data.get('shi_tomasi', {})
                candidate_height = len(result['detections']) * 200
                total_content_height = 400 + candidate_height

                metrics_panel = np.zeros((total_content_height, panel_width, 3), dtype=np.uint8)
                metrics_panel[:] = (40, 40, 40)

                line_height = 22
                y_pos = 30
                cv2.putText(metrics_panel, f"=== ROI {i+1} Metrics ===", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_pos += line_height + 5

                # Shi-Tomasi corner info
                corners = shi_tomasi.get('corners')
                num_corners = len(corners) if corners is not None else 0
                corner_color = (0, 255, 0) if num_corners == 5 else (0, 0, 255)
                cv2.putText(metrics_panel, f"Corners Found: {num_corners}/5", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, corner_color, 1)
                y_pos += line_height

                if shi_tomasi.get('has_5_corners'):
                    # Parallel check results - opposite sides must be parallel
                    parallel_diff_tb = shi_tomasi.get('parallel_diff_tb', 0)
                    parallel_diff_lr = shi_tomasi.get('parallel_diff_lr', 0)

                    tb_color = (0, 255, 0) if parallel_diff_tb < 20 else (0, 0, 255)
                    cv2.putText(metrics_panel, f"Top || Bottom: {parallel_diff_tb:.1f}deg", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, tb_color, 1)
                    y_pos += line_height

                    lr_color = (0, 255, 0) if parallel_diff_lr < 20 else (0, 0, 255)
                    cv2.putText(metrics_panel, f"Left || Right: {parallel_diff_lr:.1f}deg", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, lr_color, 1)
                    y_pos += line_height

                    sides_parallel = shi_tomasi.get('sides_parallel', False)
                    sp_color = (0, 255, 0) if sides_parallel else (0, 0, 255)
                    cv2.putText(metrics_panel, f"All Opposite Sides ||: {'YES' if sides_parallel else 'NO'}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, sp_color, 1)
                    y_pos += line_height + 5

                    # Diagonal intersection check
                    diag_to_mid = shi_tomasi.get('diag_to_mid_dist')
                    if diag_to_mid is not None:
                        diag_color = (0, 255, 0) if diag_to_mid < 15 else (0, 165, 255)
                        cv2.putText(metrics_panel, f"Diag->Mid Dist: {diag_to_mid:.1f}px", (10, y_pos),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, diag_color, 1)
                        y_pos += line_height

                    diag_at_mid = shi_tomasi.get('diagonals_intersect_at_mid', False)
                    dam_color = (0, 255, 0) if diag_at_mid else (0, 0, 255)
                    cv2.putText(metrics_panel, f"Diags Meet at Mid: {'YES' if diag_at_mid else 'NO'}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, dam_color, 1)
                    y_pos += line_height + 5

                    # Final result
                    is_valid = shi_tomasi.get('is_valid_x_pattern', False)
                    result_color = (0, 255, 0) if is_valid else (0, 0, 255)
                    cv2.putText(metrics_panel, f"Valid X-Pattern: {'YES' if is_valid else 'NO'}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, result_color, 2)
                    y_pos += line_height + 10

                y_pos += 10

                # === DETECTION DETAILS SECTION ===
                cv2.putText(metrics_panel, "=== All Candidates ===", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += line_height + 5

                for det_idx, rd in enumerate(result['detections']):
                    ar = float(rd['w']) / rd['h'] if rd['h'] > 0 else 0
                    ext = rd.get('extent', 0)
                    sol = rd.get('solidity', 0)

                    # Color code by vertex count
                    if rd['vertices'] == 4:
                        det_color = (0, 255, 0)  # Green
                        status = "[PASS]"
                    elif rd['vertices'] == 3:
                        det_color = (0, 255, 255)  # Yellow
                        status = "[3V]"
                    else:
                        det_color = (128, 128, 128)  # Gray
                        status = f"[{rd['vertices']}V]"

                    cv2.putText(metrics_panel, f"Candidate {det_idx+1} {status}:", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, det_color, 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Vertices: {rd['vertices']}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Area: {rd['area']} px", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Size: {rd['w']}x{rd['h']} px", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Aspect Ratio: {ar:.3f}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Extent: {ext:.3f}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Solidity: {sol:.3f}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Circularity: {rd['circularity']:.3f}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height

                    # Show parallel edges info
                    parallel_color = (0, 255, 0) if rd.get('has_parallel', False) else (0, 0, 255)
                    cv2.putText(metrics_panel, f"  Has Parallel: {rd.get('has_parallel', 'N/A')}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, parallel_color, 1)
                    y_pos += line_height + 10

                # Set visible height (what fits on screen)
                visible_height = max(roi_scaled.shape[0], 700)  # At least 700px or match ROI height
                actual_content_height = y_pos + 20  # Actual height used

                # Crop metrics panel to actual content height
                metrics_panel = metrics_panel[:actual_content_height, :]

                # Store scroll data for this ROI
                roi_data['metrics_panel'] = metrics_panel
                roi_data['visible_height'] = visible_height
                roi_data['actual_content_height'] = actual_content_height
                roi_data['scroll_max'] = max(0, actual_content_height - visible_height)
                roi_data['scroll_pos'] = 0
                roi_data['roi_scaled'] = roi_scaled.copy()
                roi_data['corner_scaled'] = corner_scaled.copy()
                roi_data['panel_width'] = panel_width

                # Initial display
                scroll_pos = 0
                scroll_max = roi_data['scroll_max']

                # Get visible portion of metrics panel
                metrics_visible = metrics_panel[scroll_pos:scroll_pos + visible_height, :]

                # Pad if needed
                if metrics_visible.shape[0] < visible_height:
                    pad = np.zeros((visible_height - metrics_visible.shape[0], panel_width, 3), dtype=np.uint8)
                    metrics_visible = np.vstack([metrics_visible, pad])

                # Ensure same height for combining
                panel_height = visible_height
                roi_scaled_display = roi_scaled.copy()
                if roi_scaled_display.shape[0] < panel_height:
                    pad = np.zeros((panel_height - roi_scaled_display.shape[0], roi_scaled_display.shape[1], 3), dtype=np.uint8)
                    roi_scaled_display = np.vstack([roi_scaled_display, pad])
                elif roi_scaled_display.shape[0] > panel_height:
                    roi_scaled_display = roi_scaled_display[:panel_height, :]

                combined = np.hstack([roi_scaled_display, metrics_visible])

                # Add scroll indicator if content is scrollable
                if scroll_max > 0:
                    indicator_text = f"[Scroll: {scroll_pos}/{scroll_max}] Use W/X keys to scroll"
                    cv2.putText(combined, indicator_text, (roi_scaled_display.shape[1] + 10, panel_height - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1)

                cv2.namedWindow(f'ROI {i+1}', cv2.WINDOW_NORMAL)
                cv2.imshow(f'ROI {i+1}', combined)

                # Show Shi-Tomasi corner visualization
                cv2.namedWindow(f'ROI {i+1} Corners', cv2.WINDOW_NORMAL)
                cv2.imshow(f'ROI {i+1} Corners', corner_scaled)

                binary_scaled = cv2.resize(result['binary'], None, fx=scale, fy=scale,
                                          interpolation=cv2.INTER_NEAREST)
                cv2.namedWindow(f'ROI {i+1} Binary', cv2.WINDOW_NORMAL)
                cv2.imshow(f'ROI {i+1} Binary', binary_scaled)


                # Draw on main frame
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

        # Draw refined detections on main frame (only if show_viz)
        if show_viz:
            for rd in frame_refined_detections:
                cv2.rectangle(frame, (rd['x'], rd['y']),
                             (rd['x'] + rd['w'], rd['y'] + rd['h']), (0, 255, 0), 2)
                # Draw Shi-Tomasi center point (the X intersection)
                if 'center_x' in rd and 'center_y' in rd:
                    cv2.drawMarker(frame, (rd['center_x'], rd['center_y']),
                                  (0, 0, 255), cv2.MARKER_CROSS, 20, 3)
                    cv2.circle(frame, (rd['center_x'], rd['center_y']), 5, (0, 255, 255), -1)
                cv2.putText(frame, f"A:{rd['area']}", (rd['x'], rd['y'] - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


            # Add info
            cv2.putText(frame, f"Frame: {frame_number} ({frame_idx+1}/{len(all_detections)}) | "
                       f"Original: {len(detections)} | Refined: {len(frame_refined_detections)}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

            # Show full frame at full resolution with resizable window
            cv2.namedWindow('Full Frame', cv2.WINDOW_NORMAL)
            cv2.imshow('Full Frame', frame)

        # Helper function to update scrollable ROI windows
        def update_roi_display(roi_data):
            i = roi_data['index']
            metrics_panel = roi_data.get('metrics_panel')
            if metrics_panel is None:
                return

            visible_height = roi_data['visible_height']
            scroll_pos = roi_data['scroll_pos']
            scroll_max = roi_data['scroll_max']
            panel_width = roi_data['panel_width']
            roi_scaled = roi_data['roi_scaled']

            # Get visible portion of metrics panel
            metrics_visible = metrics_panel[scroll_pos:scroll_pos + visible_height, :]

            # Pad if needed
            if metrics_visible.shape[0] < visible_height:
                pad = np.zeros((visible_height - metrics_visible.shape[0], panel_width, 3), dtype=np.uint8)
                metrics_visible = np.vstack([metrics_visible, pad])

            # Ensure same height for combining
            panel_height = visible_height
            roi_scaled_display = roi_scaled.copy()
            if roi_scaled_display.shape[0] < panel_height:
                pad = np.zeros((panel_height - roi_scaled_display.shape[0], roi_scaled_display.shape[1], 3), dtype=np.uint8)
                roi_scaled_display = np.vstack([roi_scaled_display, pad])
            elif roi_scaled_display.shape[0] > panel_height:
                roi_scaled_display = roi_scaled_display[:panel_height, :]

            combined = np.hstack([roi_scaled_display, metrics_visible])

            # Add scroll indicator if content is scrollable
            if scroll_max > 0:
                indicator_text = f"[Scroll: {scroll_pos}/{scroll_max}] Use W/X keys to scroll"
                cv2.putText(combined, indicator_text, (roi_scaled_display.shape[1] + 10, panel_height - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1)

            cv2.imshow(f'ROI {i+1}', combined)

        # Wait for key with scroll support (only if show_viz is enabled)
        if show_viz:
            while True:
                key = cv2.waitKey(50) & 0xFF

                # Scroll controls (W = up, X = down to avoid conflict with S=save)
                scroll_step = 50
                needs_update = False

                if key == ord('w') or key == ord('W'):  # Scroll up
                    for roi_data in roi_data_list:
                        if roi_data.get('scroll_max', 0) > 0:
                            roi_data['scroll_pos'] = max(0, roi_data['scroll_pos'] - scroll_step)
                            needs_update = True
                elif key == ord('x') or key == ord('X'):  # Scroll down
                    for roi_data in roi_data_list:
                        if roi_data.get('scroll_max', 0) > 0:
                            roi_data['scroll_pos'] = min(roi_data['scroll_max'], roi_data['scroll_pos'] + scroll_step)
                            needs_update = True

                if needs_update:
                    for roi_data in roi_data_list:
                        update_roi_display(roi_data)
                    continue

                # Exit loop on action keys
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    with open(refined_path, 'w') as f:
                        json.dump({
                            "video_path": video_path,
                            "total_frames_with_detections": len(refined_detections),
                            "detections": refined_detections
                        }, f, indent=2)
                    print(f"Saved refined detections to {refined_path}")
                elif key == ord('v'):
                    show_viz = not show_viz
                    print(f"Visualizations: {'ON' if show_viz else 'OFF'}")
                elif key != 255:  # Any other key (except no key) - move to next frame
                    break

            if key == ord('q'):
                break

            # Close only the ROI windows that were actually created
            for roi_data in roi_data_list:
                i = roi_data['index']
                cv2.destroyWindow(f'ROI {i+1}')
                cv2.destroyWindow(f'ROI {i+1} Binary')
                cv2.destroyWindow(f'ROI {i+1} Corners')

    # Save final refined detections
    with open(refined_path, 'w') as f:
        json.dump({
            "video_path": video_path,
            "total_frames_with_detections": len(refined_detections),
            "detections": refined_detections
        }, f, indent=2)

    # Print final summary
    print(f"\n\n{'='*50}")
    print(f"SECOND PASS COMPLETE - SUMMARY")
    print(f"{'='*50}")
    print(f"Total frames processed: {total_frames}")
    print(f"Total ROIs processed: {total_rois_processed}")
    print(f"ROIs passing line check: {total_rois_passed} ({100*total_rois_passed/max(1,total_rois_processed):.1f}%)")
    print(f"Frames with valid detections: {frames_with_valid_detections}")
    print(f"Refined detections saved to: {refined_path}")
    print(f"{'='*50}")

    cv2.destroyAllWindows()

    return refined_detections


# ============== MAIN ==============
if __name__ == "__main__":
    print(f"Run mode: {RUN_MODE}")

    if RUN_MODE == 'first':
        run_first_pass()
    elif RUN_MODE == 'second':
        run_second_pass()
    elif RUN_MODE == 'both':
        first_pass_results = run_first_pass()
        run_second_pass(first_pass_results)
    else:
        print(f"Unknown run mode: {RUN_MODE}")
