# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

import cv2
import json
import numpy as np

from detection_utils import (
    process_frame, draw_detections, get_params_from_trackbars,
    create_trackbars, show_all_visualizations
)
from video_utils import (
    batch_extract_frames, batch_extract_frames_chunked,
    get_single_frame, get_video_info
)
from line_utils import (
    get_line_angle, get_line_midpoint, get_line_length,
    merge_similar_lines, group_lines_by_angle,
    check_quadrilateral_pattern
)


# ============== RUN MODE ==============
# Options: 'first', 'second', 'both'
RUN_MODE = 'both'
# ======================================

# Setup Video Source
video_path = r"C:\Users\koala\Downloads\100GOPRO\100GOPRO\GX010007.MP4"
detections_path = r"C:\Users\koala\PycharmProjects\PythonProject\detections.json"
refined_path = r"C:\Users\koala\PycharmProjects\PythonProject\refined_detections.json"


def run_first_pass():
    """First pass - scan video at lower resolution to find candidate detections"""
    cap = cv2.VideoCapture(video_path)
    all_detections = []

    # Create tuning window
    create_trackbars('Tuning')

    # Get the FPS of your specific video
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30

    # Calculate the target frame
    target_frame = (2.2 * 60 + 46) * fps
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    print("=== FIRST PASS ===")
    print("Controls: 'q' = quit, 'p' = pause")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video or error.")
            break

        frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # Resize for performance
        frame_small = cv2.resize(frame, (1280, 720))

        # Get params and process
        params = get_params_from_trackbars('Tuning')
        result = process_frame(frame_small, params)

        # Scale detections to original frame size
        scale_x = frame.shape[1] / frame_small.shape[1]
        scale_y = frame.shape[0] / frame_small.shape[0]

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

        # Draw and show
        display = draw_detections(frame_small, result)
        cv2.putText(display, f"Frame: {frame_number} | Detections: {len(result['detections'])}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Detection Feed', display)

        # Show all visualizations
        show_all_visualizations(result, frame_small)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            cv2.waitKey(-1)

    cap.release()
    cv2.destroyAllWindows()

    # Save detections
    with open(detections_path, 'w') as f:
        json.dump({
            "video_path": video_path,
            "total_frames_with_detections": len(all_detections),
            "detections": all_detections
        }, f, indent=2)
    print(f"First pass complete! Detections saved to {detections_path}")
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
    """Second pass - process detected areas at full resolution"""

    # Load detections from file if not provided
    if first_pass_detections is None:
        with open(detections_path, 'r') as f:
            data = json.load(f)
        all_detections = data['detections']
    else:
        all_detections = first_pass_detections

    print(f"\n=== SECOND PASS ===")
    print(f"Processing {len(all_detections)} frames with detections")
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

    # Create tuning window with additional controls
    create_trackbars('Tuning')
    def nothing(x): pass
    cv2.createTrackbar('Padding', 'Tuning', 50, 200, nothing)
    cv2.createTrackbar('HoughThresh', 'Tuning', 30, 200, nothing)
    cv2.createTrackbar('MinLineLen', 'Tuning', 20, 200, nothing)
    cv2.createTrackbar('MaxLineGap', 'Tuning', 10, 50, nothing)

    refined_detections = []

    # === BATCH FRAME EXTRACTION ===
    # Extract all needed frame numbers (with skip)
    frames_to_process = []
    for frame_idx, frame_data in enumerate(all_detections):
        if frame_idx % 3 != 0:
            continue  # Skip every 3rd frame
        frames_to_process.append((frame_idx, frame_data))

    # Get all frame numbers we need
    frame_numbers = [fd['frame_number'] for _, fd in frames_to_process]

    print(f"Batch extracting {len(frame_numbers)} frames...")
    # Use full resolution for second pass (scale_factor=1.0)
    # For faster processing, you can set scale_factor=0.5 for half resolution
    frames_cache, (cached_width, cached_height) = batch_extract_frames(video_path, frame_numbers, scale_factor=1.0)
    print(f"Extracted {len(frames_cache)} frames into cache ({cached_width}x{cached_height})")

    # Update dimensions if we're using scaled frames
    width, height = cached_width, cached_height

    show_viz = True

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



        frame_refined_detections = []
        padding = cv2.getTrackbarPos('Padding', 'Tuning')

        # Store ROI data for display later (only if we have valid detections)
        roi_data_list = []
        frame_rois_passed = 0

        # FIRST PASS: Process all ROIs and check for 4-vertex detections
        for i, det in enumerate(detections):
            total_rois_processed += 1
            x, y, w, h = det['x'], det['y'], det['w'], det['h']

            # Extract ROI with padding
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)

            roi = frame[y1:y2, x1:x2].copy()
            if roi.size == 0:
                continue

            # Process ROI
            params = get_params_from_trackbars('Tuning')
            result = process_frame(roi, params)

            if not result['detections']:
                continue
            # Perform line analysis early for filtering
            hough_thresh = cv2.getTrackbarPos('HoughThresh', 'Tuning')
            min_line_len = cv2.getTrackbarPos('MinLineLen', 'Tuning')
            max_line_gap = cv2.getTrackbarPos('MaxLineGap', 'Tuning')

            lines = cv2.HoughLinesP(result['binary'],
                                    rho=1,
                                    theta=np.pi/180,
                                    threshold=max(1, hough_thresh),
                                    minLineLength=max(1, min_line_len),
                                    maxLineGap=max(1, max_line_gap))

            merged_lines = merge_similar_lines(lines, angle_thresh=10, dist_thresh=15)
            line_groups = group_lines_by_angle(merged_lines, angle_thresh=15)
            is_quad, parallel_groups, intersections, corner_quality, group_angle_diff, valid_intersection_count, x_pattern_lines = check_quadrilateral_pattern(merged_lines, angle_thresh=20, proximity_thresh=50)

            # Check for 4-vertex detections AND valid quadrilateral pattern
            has_4vertex = any(rd['vertices'] == 4 for rd in result['detections'])
            has_valid_lines = is_quad  # Removed corner_quality threshold - just need the pattern
            has_valid_lines = has_valid_lines and corner_quality >= 0.3
            # Collect refined detections
            for rd in result['detections']:
                vertices = rd['vertices']
                if vertices != 4:
                    continue

                aspect_ratio = float(rd['w']) / rd['h'] if rd['h'] > 0 else 0
                extent = float(rd['area']) / (rd['w'] * rd['h']) if (rd['w'] * rd['h']) > 0 else 0

                full_det = {
                    "x": x1 + rd['x'],
                    "y": y1 + rd['y'],
                    "w": rd['w'],
                    "h": rd['h'],
                    "area": rd['area'],
                    "vertices": vertices,
                    "circularity": rd['circularity'],
                    "aspect_ratio": round(aspect_ratio, 3),
                    "extent": round(extent, 3)
                }
                frame_refined_detections.append(full_det)

            # Store ROI data for later display (only if passes line check)
            if has_4vertex and has_valid_lines:
                frame_rois_passed += 1
                total_rois_passed += 1
                roi_data_list.append({
                    'index': i,
                    'roi': roi,
                    'result': result,
                    'det': det,
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    # Pre-computed line analysis
                    'lines': lines,
                    'merged_lines': merged_lines,
                    'line_groups': line_groups,
                    'is_quad': is_quad,
                    'parallel_groups': parallel_groups,
                    'intersections': intersections,
                    'corner_quality': corner_quality,
                    'group_angle_diff': group_angle_diff,
                    'valid_intersection_count': valid_intersection_count,
                    'x_pattern_lines': x_pattern_lines,
                    'has_valid_lines': has_valid_lines
                })

        # Skip frames with no ROIs that pass the line check
        if not roi_data_list:
            continue

        # Found valid detections
        frames_with_valid_detections += 1
        print(f"\n  >> Found {len(roi_data_list)} valid ROI(s)! (Total valid frames: {frames_with_valid_detections})")

        # Store refined detections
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

                # Use pre-computed line analysis
                lines = roi_data['lines']
                merged_lines = roi_data['merged_lines']
                line_groups = roi_data['line_groups']
                is_quad = roi_data['is_quad']
                parallel_groups = roi_data['parallel_groups']
                intersections = roi_data['intersections']
                corner_quality = roi_data['corner_quality']
                group_angle_diff = roi_data['group_angle_diff']
                valid_intersection_count = roi_data['valid_intersection_count']
                x_pattern_lines = roi_data['x_pattern_lines']

                # Create set of lines that are part of X pattern for quick lookup
                x_pattern_line_set = set()
                for l1, l2 in x_pattern_lines:
                    x_pattern_line_set.add(tuple(l1))
                    x_pattern_line_set.add(tuple(l2))

                # Draw ROI visualizations
                roi_display = draw_detections(roi, result, show_rejected=True)

                # Create Hough Lines overlay with merged lines
                hough_display = roi.copy()
                num_raw_lines = len(lines) if lines is not None else 0
                num_merged_lines = len(merged_lines)

                # Draw merged lines with color-coded groups and numbered labels
                colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
                line_info_list = []  # Store line info for the panel
                line_number = 1

                for group_idx, group in enumerate(line_groups):
                    color = colors[group_idx % len(colors)]
                    for line in group:
                        x1_l, y1_l, x2_l, y2_l = line

                        # Check if this line is part of X pattern
                        is_x_line = tuple(line) in x_pattern_line_set

                        # Calculate line properties
                        length = get_line_length(line)
                        angle = get_line_angle(line)
                        midpoint = get_line_midpoint(line)

                        # Draw line - highlight X pattern lines
                        if is_x_line:
                            # Draw thick cyan outline for X pattern lines
                            cv2.line(hough_display, (x1_l, y1_l), (x2_l, y2_l), (255, 255, 0), 6)  # Thick cyan outline
                        cv2.line(hough_display, (x1_l, y1_l), (x2_l, y2_l), color, 2)

                        # Draw endpoints - larger for X pattern lines
                        endpoint_size = 6 if is_x_line else 3
                        endpoint_color = (0, 255, 255) if is_x_line else (255, 255, 255)
                        cv2.circle(hough_display, (x1_l, y1_l), endpoint_size, endpoint_color, -1)
                        cv2.circle(hough_display, (x2_l, y2_l), endpoint_size, endpoint_color, -1)

                        # Draw numbered label at midpoint
                        label_pos = (int(midpoint[0]), int(midpoint[1]))
                        bg_color = (0, 255, 255) if is_x_line else (0, 0, 0)  # Yellow background for X pattern
                        cv2.circle(hough_display, label_pos, 12 if is_x_line else 10, bg_color, -1)
                        cv2.circle(hough_display, label_pos, 12 if is_x_line else 10, color, 2)
                        cv2.putText(hough_display, str(line_number), (label_pos[0]-5, label_pos[1]+4),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0) if is_x_line else (255, 255, 255), 1)

                        # Store info for panel
                        line_info_list.append({
                            'num': line_number,
                            'length': length,
                            'angle': angle,
                            'group': group_idx + 1,
                            'color': color,
                            'start': (x1_l, y1_l),
                            'end': (x2_l, y2_l),
                            'is_x_pattern': is_x_line
                        })
                        line_number += 1

                # Draw intersections if quadrilateral pattern found
                for pt in intersections:
                    cv2.circle(hough_display, (int(pt[0]), int(pt[1])), 5, (0, 255, 255), -1)

                # Draw accepted 4-vertex detection in bright green
                for rd in result['detections']:
                    if rd['vertices'] == 4:
                        rx, ry, rw, rh = rd['x'], rd['y'], rd['w'], rd['h']
                        cv2.rectangle(roi_display, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)

                scale = 4
                roi_scaled = cv2.resize(roi_display, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_NEAREST)
                hough_scaled = cv2.resize(hough_display, None, fx=scale, fy=scale,
                                         interpolation=cv2.INTER_NEAREST)

                # Create metrics side panel (taller to fit line info)
                panel_width = 300
                panel_height = max(roi_scaled.shape[0], 500 + len(line_info_list) * 60)
                metrics_panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
                metrics_panel[:] = (40, 40, 40)

                line_height = 22
                y_pos = 30
                cv2.putText(metrics_panel, f"=== ROI {i+1} Metrics ===", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_pos += line_height + 5

                # Line analysis info
                cv2.putText(metrics_panel, f"Raw Lines: {num_raw_lines}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_pos += line_height
                cv2.putText(metrics_panel, f"Merged Lines: {num_merged_lines}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_pos += line_height
                cv2.putText(metrics_panel, f"Parallel Groups: {len(line_groups)}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_pos += line_height

                # Show group sizes
                group_sizes = [len(g) for g in line_groups]
                cv2.putText(metrics_panel, f"Group sizes: {group_sizes}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                y_pos += line_height

                # Quadrilateral pattern check
                quad_color = (0, 255, 0) if is_quad else (0, 0, 255)
                cv2.putText(metrics_panel, f"Quad Pattern: {'YES' if is_quad else 'NO'}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, quad_color, 1)
                y_pos += line_height

                # Group angle difference
                angle_color = (0, 255, 0) if 60 <= group_angle_diff <= 120 else (0, 0, 255)
                cv2.putText(metrics_panel, f"Group Angle Diff: {group_angle_diff:.1f}deg", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, angle_color, 1)
                y_pos += line_height

                cv2.putText(metrics_panel, f"Intersections: {len(intersections)}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_pos += line_height

                # Valid X patterns (parallel opposite endpoints)
                valid_int_color = (0, 255, 0) if valid_intersection_count >= 1 else (0, 0, 255)
                cv2.putText(metrics_panel, f"X Pattern Count: {valid_intersection_count}", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, valid_int_color, 1)
                y_pos += line_height

                quality_color = (0, 255, 0) if corner_quality > 50 else (0, 165, 255) if corner_quality > 25 else (0, 0, 255)
                cv2.putText(metrics_panel, f"Corner Quality: {corner_quality:.1f}%", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, quality_color, 1)
                y_pos += line_height + 10

                # === LINE DETAILS SECTION ===
                cv2.putText(metrics_panel, "=== Line Details ===", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += line_height + 5

                for line_info in line_info_list:
                    # Draw colored indicator
                    indicator_color = (0, 255, 255) if line_info.get('is_x_pattern') else line_info['color']
                    cv2.circle(metrics_panel, (20, y_pos - 5), 8, indicator_color, -1)
                    cv2.putText(metrics_panel, str(line_info['num']), (16, y_pos - 1),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0) if line_info.get('is_x_pattern') else (255, 255, 255), 1)

                    # Line number, group, and X pattern indicator
                    x_marker = " [X]" if line_info.get('is_x_pattern') else ""
                    cv2.putText(metrics_panel, f"Line {line_info['num']} (Grp {line_info['group']}){x_marker}", (35, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255) if line_info.get('is_x_pattern') else (255, 255, 255), 1)
                    y_pos += line_height - 4

                    # Length and angle
                    cv2.putText(metrics_panel, f"  Len: {line_info['length']:.1f}px  Ang: {line_info['angle']:.1f}deg", (35, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
                    y_pos += line_height - 4

                    # Start and end points
                    cv2.putText(metrics_panel, f"  ({line_info['start'][0]},{line_info['start'][1]})->({line_info['end'][0]},{line_info['end'][1]})", (35, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
                    y_pos += line_height + 2

                y_pos += 10

                # === DETECTION DETAILS SECTION ===
                cv2.putText(metrics_panel, "=== Detection Details ===", (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += line_height + 5

                for det_idx, rd in enumerate(result['detections']):
                    if rd['vertices'] != 4:
                        continue
                    ar = float(rd['w']) / rd['h'] if rd['h'] > 0 else 0
                    ext = float(rd['area']) / (rd['w'] * rd['h']) if (rd['w'] * rd['h']) > 0 else 0

                    cv2.putText(metrics_panel, f"Detection {det_idx+1}:", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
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
                    cv2.putText(metrics_panel, f"  Circularity: {rd['circularity']:.3f}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height
                    cv2.putText(metrics_panel, f"  Extent: {ext:.3f}", (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_pos += line_height + 10

                # Ensure same height for combining
                if roi_scaled.shape[0] < panel_height:
                    pad = np.zeros((panel_height - roi_scaled.shape[0], roi_scaled.shape[1], 3), dtype=np.uint8)
                    roi_scaled = np.vstack([roi_scaled, pad])
                if hough_scaled.shape[0] < panel_height:
                    pad = np.zeros((panel_height - hough_scaled.shape[0], hough_scaled.shape[1], 3), dtype=np.uint8)
                    hough_scaled = np.vstack([hough_scaled, pad])

                combined = np.hstack([roi_scaled, metrics_panel])

                cv2.namedWindow(f'ROI {i+1}', cv2.WINDOW_NORMAL)
                cv2.imshow(f'ROI {i+1}', combined)
                cv2.namedWindow(f'ROI {i+1} Hough Lines', cv2.WINDOW_NORMAL)
                cv2.imshow(f'ROI {i+1} Hough Lines', hough_scaled)

                binary_scaled = cv2.resize(result['binary'], None, fx=scale, fy=scale,
                                          interpolation=cv2.INTER_NEAREST)
                cv2.namedWindow(f'ROI {i+1} Binary', cv2.WINDOW_NORMAL)
                cv2.imshow(f'ROI {i+1} Binary', binary_scaled)

                # Draw on main frame
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

        # Draw refined detections on main frame
        for rd in frame_refined_detections:
            cv2.rectangle(frame, (rd['x'], rd['y']),
                         (rd['x'] + rd['w'], rd['y'] + rd['h']), (0, 255, 0), 2)
            cv2.putText(frame, f"A:{rd['area']}", (rd['x'], rd['y'] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


        # Add info
        cv2.putText(frame, f"Frame: {frame_number} ({frame_idx+1}/{len(all_detections)}) | "
                   f"Original: {len(detections)} | Refined: {len(frame_refined_detections)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        # Show full frame at full resolution with resizable window
        cv2.namedWindow('Full Frame', cv2.WINDOW_NORMAL)
        cv2.imshow('Full Frame', frame)

        key = cv2.waitKey(0) & 0xFF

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

        # Close only the ROI windows that were actually created
        for roi_data in roi_data_list:
            i = roi_data['index']
            cv2.destroyWindow(f'ROI {i+1}')
            cv2.destroyWindow(f'ROI {i+1} Binary')
            cv2.destroyWindow(f'ROI {i+1} Hough Lines')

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
