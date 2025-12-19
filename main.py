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


def get_line_angle(line):
    """Get angle of a line in degrees (0-180)"""
    x1, y1, x2, y2 = line
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    if angle < 0:
        angle += 180
    return angle


def get_line_midpoint(line):
    """Get midpoint of a line"""
    x1, y1, x2, y2 = line
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def get_line_length(line):
    """Get length of a line"""
    x1, y1, x2, y2 = line
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def point_to_line_distance(point, line):
    """Calculate perpendicular distance from point to line"""
    x0, y0 = point
    x1, y1, x2, y2 = line

    # Line length squared
    line_len_sq = (x2 - x1)**2 + (y2 - y1)**2
    if line_len_sq == 0:
        return np.sqrt((x0 - x1)**2 + (y0 - y1)**2)

    # Project point onto line
    t = max(0, min(1, ((x0 - x1) * (x2 - x1) + (y0 - y1) * (y2 - y1)) / line_len_sq))
    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)

    return np.sqrt((x0 - proj_x)**2 + (y0 - proj_y)**2)


def lines_are_similar(line1, line2, angle_thresh=10, dist_thresh=15):
    """Check if two lines are similar (same angle and close proximity)"""
    # Fast angle check first
    angle1 = get_line_angle(line1)
    angle2 = get_line_angle(line2)

    angle_diff = abs(angle1 - angle2)
    if angle_diff > 90:
        angle_diff = 180 - angle_diff

    if angle_diff > angle_thresh:
        return False

    # Check proximity (distance between midpoints)
    mid1 = get_line_midpoint(line1)
    mid2 = get_line_midpoint(line2)
    dist_sq = (mid1[0] - mid2[0])**2 + (mid1[1] - mid2[1])**2

    return dist_sq < dist_thresh * dist_thresh


def merge_lines(lines_group):
    """Merge a group of similar lines into one"""
    if len(lines_group) == 0:
        return None
    if len(lines_group) == 1:
        return lines_group[0]

    # Collect all endpoints
    all_points = []
    for line in lines_group:
        all_points.append((line[0], line[1]))
        all_points.append((line[2], line[3]))

    # Get average angle
    avg_angle = np.mean([get_line_angle(l) for l in lines_group])
    angle_rad = np.radians(avg_angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    # Project and find extremes
    projections = [(pt[0] * cos_a + pt[1] * sin_a, pt) for pt in all_points]
    projections.sort(key=lambda x: x[0])

    p1, p2 = projections[0][1], projections[-1][1]
    return (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))


def merge_similar_lines(lines, angle_thresh=10, dist_thresh=15):
    """Merge all similar lines into groups - optimized"""
    if lines is None or len(lines) == 0:
        return []

    line_list = [tuple(l[0]) for l in lines]
    n = len(line_list)

    # Pre-compute angles for speed
    angles = [get_line_angle(l) for l in line_list]
    midpoints = [get_line_midpoint(l) for l in line_list]

    merged = []
    used = [False] * n

    for i in range(n):
        if used[i]:
            continue

        group = [line_list[i]]
        used[i] = True

        for j in range(i + 1, n):
            if used[j]:
                continue

            # Fast angle check
            angle_diff = abs(angles[i] - angles[j])
            if angle_diff > 90:
                angle_diff = 180 - angle_diff
            if angle_diff > angle_thresh:
                continue

            # Fast distance check
            dist_sq = (midpoints[i][0] - midpoints[j][0])**2 + (midpoints[i][1] - midpoints[j][1])**2
            if dist_sq < dist_thresh * dist_thresh:
                group.append(line_list[j])
                used[j] = True

        merged_line = merge_lines(group)
        if merged_line:
            merged.append(merged_line)

    return merged


def group_lines_by_angle(lines, angle_thresh=15):
    """Group lines by their angle into parallel groups - optimized"""
    if len(lines) == 0:
        return []

    n = len(lines)
    angles = [get_line_angle(l) for l in lines]

    groups = []
    used = [False] * n

    for i in range(n):
        if used[i]:
            continue

        group = [lines[i]]
        used[i] = True

        for j in range(i + 1, n):
            if used[j]:
                continue

            angle_diff = abs(angles[i] - angles[j])
            if angle_diff > 90:
                angle_diff = 180 - angle_diff

            if angle_diff < angle_thresh:
                group.append(lines[j])
                used[j] = True

        groups.append(group)

    return groups


def lines_intersect(line1, line2):
    """Check if two lines intersect and return intersection point"""
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def check_quadrilateral_pattern(lines, angle_thresh=20, proximity_thresh=50):
    """
    Check if lines form an X pattern (quadrilateral marker):
    - 2 lines that intersect at 60-120 degree angles
    - The lines connecting opposite endpoints should be roughly parallel
    Returns: (is_valid, parallel_groups, intersections, corner_quality, angle_diff, valid_intersection_count, x_pattern_lines)
    """
    if len(lines) < 2:
        return False, [], [], 0, 0, 0, []

    # Group lines by angle
    groups = group_lines_by_angle(lines, angle_thresh)

    # Need at least 2 groups
    if len(groups) < 2:
        return False, groups, [], 0, 0, 0, []

    # Get two largest groups
    groups.sort(key=len, reverse=True)
    group1 = groups[0][:2] if len(groups[0]) >= 2 else groups[0]
    group2 = groups[1][:2] if len(groups[1]) >= 2 else groups[1]

    # Check angle between groups (should be 60-120 degrees for good X pattern)
    angle1 = np.mean([get_line_angle(l) for l in group1])
    angle2 = np.mean([get_line_angle(l) for l in group2])

    angle_diff = abs(angle1 - angle2)
    if angle_diff > 90:
        angle_diff = 180 - angle_diff

    # Require 60-120 degree angle between groups
    is_good_angle = 60 <= angle_diff <= 120

    # Find intersections between the two groups and verify X pattern
    intersections = []
    valid_intersections = []
    x_pattern_lines = []  # Store pairs of lines that form X pattern

    for l1 in group1:
        for l2 in group2:
            pt = lines_intersect(l1, l2)
            if pt:
                # Calculate actual angle between these two specific lines
                a1 = get_line_angle(l1)
                a2 = get_line_angle(l2)
                line_angle_diff = abs(a1 - a2)
                if line_angle_diff > 90:
                    line_angle_diff = 180 - line_angle_diff

                intersections.append(pt)

                # Check if this intersection has good angle (60-120 degrees)
                if 60 <= line_angle_diff <= 120:
                    # Check if intersection is near the midpoint of BOTH lines
                    mid1 = get_line_midpoint(l1)
                    mid2 = get_line_midpoint(l2)
                    len1 = get_line_length(l1)
                    len2 = get_line_length(l2)

                    # Distance from intersection to each line's midpoint
                    dist_to_mid1 = np.sqrt((pt[0] - mid1[0])**2 + (pt[1] - mid1[1])**2)
                    dist_to_mid2 = np.sqrt((pt[0] - mid2[0])**2 + (pt[1] - mid2[1])**2)

                    # Intersection should be within 30% of line length from midpoint
                    mid_thresh1 = len1 * 0.3
                    mid_thresh2 = len2 * 0.3

                    is_at_midpoint = dist_to_mid1 < mid_thresh1 and dist_to_mid2 < mid_thresh2

                    if not is_at_midpoint:
                        continue  # Skip if intersection is not at midpoints

                    # Now check X pattern:
                    # For an X, the 4 endpoints form a quadrilateral
                    # The diagonals of this quadrilateral should be the two original lines
                    # So lines connecting opposite endpoints should be roughly parallel

                    # Get endpoints of both lines
                    p1_l1 = (l1[0], l1[1])  # Start of line 1
                    p2_l1 = (l1[2], l1[3])  # End of line 1
                    p1_l2 = (l2[0], l2[1])  # Start of line 2
                    p2_l2 = (l2[2], l2[3])  # End of line 2

                    # Form lines connecting endpoints (the "sides" of the X)
                    # Side 1: p1_l1 to p1_l2
                    # Side 2: p2_l1 to p2_l2
                    # These should be roughly parallel
                    side1 = (p1_l1[0], p1_l1[1], p1_l2[0], p1_l2[1])
                    side2 = (p2_l1[0], p2_l1[1], p2_l2[0], p2_l2[1])

                    # Also check the other pairing
                    # Side 3: p1_l1 to p2_l2
                    # Side 4: p2_l1 to p1_l2
                    side3 = (p1_l1[0], p1_l1[1], p2_l2[0], p2_l2[1])
                    side4 = (p2_l1[0], p2_l1[1], p1_l2[0], p1_l2[1])

                    # Check parallelism of both pairings
                    angle_side1 = get_line_angle(side1)
                    angle_side2 = get_line_angle(side2)
                    angle_side3 = get_line_angle(side3)
                    angle_side4 = get_line_angle(side4)

                    # Check if sides 1&2 are parallel
                    diff_12 = abs(angle_side1 - angle_side2)
                    if diff_12 > 90:
                        diff_12 = 180 - diff_12

                    # Check if sides 3&4 are parallel
                    diff_34 = abs(angle_side3 - angle_side4)
                    if diff_34 > 90:
                        diff_34 = 180 - diff_34

                    # For a good X pattern, both pairs should be somewhat parallel
                    # (within 30 degrees)
                    parallel_thresh = 30
                    is_parallel_12 = diff_12 < parallel_thresh
                    is_parallel_34 = diff_34 < parallel_thresh

                    # Score based on how parallel the sides are
                    parallelism_score = 100 - min(diff_12, diff_34)

                    valid_intersections.append({
                        'point': pt,
                        'angle_diff': line_angle_diff,
                        'line1': l1,
                        'line2': l2,
                        'parallel_score': parallelism_score,
                        'is_x_pattern': is_parallel_12 or is_parallel_34
                    })

                    if is_parallel_12 or is_parallel_34:
                        x_pattern_lines.append((l1, l2))

    # Check corner quality: endpoints of each line should be close to intersections
    corner_distances = []
    for line in group1 + group2:
        p1 = (line[0], line[1])
        p2 = (line[2], line[3])

        for pt in [p1, p2]:
            if intersections:
                min_dist = min(np.sqrt((pt[0] - inter[0])**2 + (pt[1] - inter[1])**2) for inter in intersections)
            else:
                min_dist = float('inf')
            corner_distances.append(min_dist)

    # Average corner distance (lower is better)
    avg_corner_dist = np.mean(corner_distances) if corner_distances else float('inf')

    # Quality score combines corner distance and X pattern score
    corner_quality = max(0, 100 - avg_corner_dist * 2)

    # Count valid X patterns
    x_pattern_count = len(x_pattern_lines)

    # Valid if we have good angle AND at least one valid X pattern intersection
    is_valid = is_good_angle and x_pattern_count >= 1

    return is_valid, [group1, group2], intersections, corner_quality, angle_diff, x_pattern_count, x_pattern_lines

# ============== RUN MODE ==============
# Options: 'first', 'second', 'both'
RUN_MODE = 'second'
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

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Create tuning window with additional controls
    create_trackbars('Tuning')
    def nothing(x): pass
    cv2.createTrackbar('Padding', 'Tuning', 50, 200, nothing)
    cv2.createTrackbar('HoughThresh', 'Tuning', 30, 200, nothing)
    cv2.createTrackbar('MinLineLen', 'Tuning', 20, 200, nothing)
    cv2.createTrackbar('MaxLineGap', 'Tuning', 10, 50, nothing)

    refined_detections = []
    show_viz = True

    # Progress tracking
    total_frames = len(all_detections)
    frames_with_valid_detections = 0
    total_rois_processed = 0
    total_rois_passed = 0

    for frame_idx, frame_data in enumerate(all_detections):
        frame_number = frame_data['frame_number']
        detections = frame_data['detections']

        # Show progress
        print(f"\rProcessing frame {frame_idx+1}/{total_frames} (frame #{frame_number}) - {len(detections)} ROIs...", end='', flush=True)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()

        if not ret:
            print(f"\nERROR: Could not read frame {frame_number}")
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

    cap.release()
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
