"""
Line analysis utilities for X-pattern detection.
Functions for line grouping, merging, intersection detection, and pattern validation.
"""

import numpy as np


def get_line_angle(line):
    """
    Get angle of a line in degrees (0-180).

    Args:
        line: Tuple (x1, y1, x2, y2)

    Returns:
        float: Angle in degrees (0-180)
    """
    x1, y1, x2, y2 = line
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    if angle < 0:
        angle += 180
    return angle


def get_line_midpoint(line):
    """
    Get midpoint of a line.

    Args:
        line: Tuple (x1, y1, x2, y2)

    Returns:
        tuple: (x, y) midpoint coordinates
    """
    x1, y1, x2, y2 = line
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def get_line_length(line):
    """
    Get length of a line.

    Args:
        line: Tuple (x1, y1, x2, y2)

    Returns:
        float: Line length in pixels
    """
    x1, y1, x2, y2 = line
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def point_to_line_distance(point, line):
    """
    Calculate perpendicular distance from point to line segment.

    Args:
        point: Tuple (x, y)
        line: Tuple (x1, y1, x2, y2)

    Returns:
        float: Distance in pixels
    """
    x0, y0 = point
    x1, y1, x2, y2 = line

    line_len_sq = (x2 - x1)**2 + (y2 - y1)**2
    if line_len_sq == 0:
        return np.sqrt((x0 - x1)**2 + (y0 - y1)**2)

    t = max(0, min(1, ((x0 - x1) * (x2 - x1) + (y0 - y1) * (y2 - y1)) / line_len_sq))
    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)

    return np.sqrt((x0 - proj_x)**2 + (y0 - proj_y)**2)


def endpoint_distance(line1, line2):
    """
    Calculate the minimum distance between any endpoints of two lines.

    Args:
        line1, line2: Tuples (x1, y1, x2, y2)

    Returns:
        float: Minimum distance between any pair of endpoints
    """
    p1_l1 = (line1[0], line1[1])
    p2_l1 = (line1[2], line1[3])
    p1_l2 = (line2[0], line2[1])
    p2_l2 = (line2[2], line2[3])

    # Calculate all 4 endpoint-to-endpoint distances
    d1 = np.sqrt((p1_l1[0] - p1_l2[0])**2 + (p1_l1[1] - p1_l2[1])**2)  # start1 to start2
    d2 = np.sqrt((p1_l1[0] - p2_l2[0])**2 + (p1_l1[1] - p2_l2[1])**2)  # start1 to end2
    d3 = np.sqrt((p2_l1[0] - p1_l2[0])**2 + (p2_l1[1] - p1_l2[1])**2)  # end1 to start2
    d4 = np.sqrt((p2_l1[0] - p2_l2[0])**2 + (p2_l1[1] - p2_l2[1])**2)  # end1 to end2

    return min(d1, d2, d3, d4)


def lines_are_similar(line1, line2, angle_thresh=10, dist_thresh=15):
    """
    Check if two lines are similar (same angle and close proximity).
    Lines are considered similar if they have similar angles AND either:
    - Their midpoints are close, OR
    - Any of their endpoints are close (for merging collinear segments)

    Args:
        line1, line2: Tuples (x1, y1, x2, y2)
        angle_thresh: Maximum angle difference in degrees
        dist_thresh: Maximum distance in pixels for merging

    Returns:
        bool: True if lines are similar
    """
    angle1 = get_line_angle(line1)
    angle2 = get_line_angle(line2)

    angle_diff = abs(angle1 - angle2)
    if angle_diff > 90:
        angle_diff = 180 - angle_diff

    if angle_diff > angle_thresh:
        return False

    # Check midpoint distance
    mid1 = get_line_midpoint(line1)
    mid2 = get_line_midpoint(line2)
    mid_dist_sq = (mid1[0] - mid2[0])**2 + (mid1[1] - mid2[1])**2

    if mid_dist_sq < dist_thresh * dist_thresh:
        return True

    # Check endpoint proximity (for collinear segments with a gap)
    min_endpoint_dist = endpoint_distance(line1, line2)
    if min_endpoint_dist < dist_thresh:
        return True

    return False


def merge_lines(lines_group):
    """
    Merge a group of similar lines into one.

    Args:
        lines_group: List of line tuples

    Returns:
        tuple: Merged line (x1, y1, x2, y2) or None
    """
    if len(lines_group) == 0:
        return None
    if len(lines_group) == 1:
        return lines_group[0]

    all_points = []
    for line in lines_group:
        all_points.append((line[0], line[1]))
        all_points.append((line[2], line[3]))

    avg_angle = np.mean([get_line_angle(l) for l in lines_group])
    angle_rad = np.radians(avg_angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    projections = [(pt[0] * cos_a + pt[1] * sin_a, pt) for pt in all_points]
    projections.sort(key=lambda x: x[0])

    p1, p2 = projections[0][1], projections[-1][1]
    return (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))


def merge_similar_lines(lines, angle_thresh=10, dist_thresh=15):
    """
    Merge all similar lines into groups - optimized.
    Lines are merged if they have similar angles AND either:
    - Their midpoints are close, OR
    - Any of their endpoints are close (for collinear segments)

    Args:
        lines: List of HoughLinesP output (Nx1x4 array)
        angle_thresh: Maximum angle difference for grouping
        dist_thresh: Maximum distance for grouping (midpoint or endpoint)

    Returns:
        list: List of merged line tuples
    """
    if lines is None or len(lines) == 0:
        return []

    line_list = [tuple(l[0]) for l in lines]
    n = len(line_list)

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

            angle_diff = abs(angles[i] - angles[j])
            if angle_diff > 90:
                angle_diff = 180 - angle_diff
            if angle_diff > angle_thresh:
                continue

            # Check midpoint distance
            mid_dist_sq = (midpoints[i][0] - midpoints[j][0])**2 + (midpoints[i][1] - midpoints[j][1])**2
            if mid_dist_sq < dist_thresh * dist_thresh:
                group.append(line_list[j])
                used[j] = True
                continue

            # Check endpoint proximity (for collinear segments with a gap)
            min_endpoint_dist = endpoint_distance(line_list[i], line_list[j])
            if min_endpoint_dist < dist_thresh:
                group.append(line_list[j])
                used[j] = True

        merged_line = merge_lines(group)
        if merged_line:
            merged.append(merged_line)

    return merged


def group_lines_by_angle(lines, angle_thresh=15):
    """
    Group lines by their angle into parallel groups - optimized.

    Args:
        lines: List of line tuples
        angle_thresh: Maximum angle difference for grouping

    Returns:
        list: List of groups, where each group is a list of line tuples
    """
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
    """
    Check if two lines intersect and return intersection point.

    Args:
        line1, line2: Tuples (x1, y1, x2, y2)

    Returns:
        tuple: (x, y) intersection point or None if parallel
    """
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def check_quadrilateral_pattern(lines, angle_thresh=20, proximity_thresh=50):
    """
    Check if lines form an X pattern (quadrilateral marker).

    Requirements:
    - 2 lines that intersect at 60-120 degree angles
    - Intersection should be near the midpoint of both lines
    - The lines connecting opposite endpoints should be roughly parallel

    Args:
        lines: List of line tuples
        angle_thresh: Maximum angle difference for grouping
        proximity_thresh: Maximum distance threshold

    Returns:
        tuple: (is_valid, parallel_groups, intersections, corner_quality,
                angle_diff, x_pattern_count, x_pattern_lines, debug_info)
    """
    debug_info = {
        'x_pattern_checks': [],  # List of dicts with side line data for visualization
        'group_info': []
    }

    if len(lines) < 2:
        return False, [], [], 0, 0, 0, [], debug_info

    groups = group_lines_by_angle(lines, angle_thresh)

    if len(groups) != 3:
        return False, groups, [], 0, 0, 0, [], debug_info

    groups.sort(key=len, reverse=True)

    for group in groups:
        debug_info['group_info'].append({
            'size': len(group),
            'lines': group
        })

    group1 = groups[0][:2] if len(groups[0]) >= 2 else groups[0]
    group2 = groups[1][:2] if len(groups[1]) >= 2 else groups[1]
    group3 = groups[2][:2] if len(groups[2]) >= 2 else groups[2]
    angle1 = np.mean([get_line_angle(l) for l in group1])
    angle2 = np.mean([get_line_angle(l) for l in group2])
    angle3 = np.mean([get_line_angle(l) for l in group3])
    angles = [angle1, angle2, angle3]
    groups = [group1, group2, group3]
    target_pair = None
    largest_diff = 0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            diff = abs(angles[i] - angles[j])
            if diff >= largest_diff:
                largest_diff = diff
                target_pair = (i, j)

    angle_diff = abs(angles[target_pair[0]] - angles[target_pair[1]])
    if angle_diff > 90:
        angle_diff = 180 - angle_diff

    is_good_angle = 60 <= angle_diff <= 120

    intersections = []
    valid_intersections = []
    x_pattern_lines = []

    for l1 in groups[target_pair[0]]:
        for l2 in groups[target_pair[1]]:
            pt = lines_intersect(l1, l2)
            if pt:
                a1 = get_line_angle(l1)
                a2 = get_line_angle(l2)
                line_angle_diff = abs(a1 - a2)
                if line_angle_diff > 90:
                    line_angle_diff = 180 - line_angle_diff

                intersections.append(pt)

                # Store basic intersection info for debug
                intersection_debug = {
                    'intersection': pt,
                    'line1': l1,
                    'line2': l2,
                    'line_angle_diff': line_angle_diff,
                    'passed_angle_check': 60 <= line_angle_diff <= 120,
                    'passed_midpoint_check': False,
                    'midpoint_details': None,
                    'parallel_check_done': False
                }

                if 60 <= line_angle_diff <= 120:
                    mid1 = get_line_midpoint(l1)
                    mid2 = get_line_midpoint(l2)
                    len1 = get_line_length(l1)
                    len2 = get_line_length(l2)

                    dist_to_mid1 = np.sqrt((pt[0] - mid1[0])**2 + (pt[1] - mid1[1])**2)
                    dist_to_mid2 = np.sqrt((pt[0] - mid2[0])**2 + (pt[1] - mid2[1])**2)

                    mid_thresh1 = len1 * 0.3
                    mid_thresh2 = len2 * 0.3

                    is_at_midpoint = dist_to_mid1 < mid_thresh1 and dist_to_mid2 < mid_thresh2

                    # Store midpoint check details
                    intersection_debug['midpoint_details'] = {
                        'mid1': mid1,
                        'mid2': mid2,
                        'len1': len1,
                        'len2': len2,
                        'dist_to_mid1': dist_to_mid1,
                        'dist_to_mid2': dist_to_mid2,
                        'mid_thresh1': mid_thresh1,
                        'mid_thresh2': mid_thresh2,
                        'is_at_midpoint': is_at_midpoint
                    }
                    intersection_debug['passed_midpoint_check'] = is_at_midpoint

                    if not is_at_midpoint:
                        debug_info['x_pattern_checks'].append(intersection_debug)
                        continue

                    # Check X pattern - opposite endpoints should form parallel lines
                    p1_l1 = (l1[0], l1[1])
                    p2_l1 = (l1[2], l1[3])
                    p1_l2 = (l2[0], l2[1])
                    p2_l2 = (l2[2], l2[3])

                    side1 = (p1_l1[0], p1_l1[1], p1_l2[0], p1_l2[1])
                    side2 = (p2_l1[0], p2_l1[1], p2_l2[0], p2_l2[1])
                    side3 = (p1_l1[0], p1_l1[1], p2_l2[0], p2_l2[1])
                    side4 = (p2_l1[0], p2_l1[1], p1_l2[0], p1_l2[1])

                    angle_side1 = get_line_angle(side1)
                    angle_side2 = get_line_angle(side2)
                    angle_side3 = get_line_angle(side3)
                    angle_side4 = get_line_angle(side4)

                    diff_12 = abs(angle_side1 - angle_side2)
                    if diff_12 > 90:
                        diff_12 = 180 - diff_12

                    diff_34 = abs(angle_side3 - angle_side4)
                    if diff_34 > 90:
                        diff_34 = 180 - diff_34

                    parallel_thresh = 30
                    is_parallel_12 = diff_12 < parallel_thresh
                    is_parallel_34 = diff_34 < parallel_thresh

                    # Update debug with parallel check info
                    intersection_debug['parallel_check_done'] = True
                    intersection_debug['p1_l1'] = p1_l1
                    intersection_debug['p2_l1'] = p2_l1
                    intersection_debug['p1_l2'] = p1_l2
                    intersection_debug['p2_l2'] = p2_l2
                    intersection_debug['side1'] = side1
                    intersection_debug['side2'] = side2
                    intersection_debug['side3'] = side3
                    intersection_debug['side4'] = side4
                    intersection_debug['angle_side1'] = angle_side1
                    intersection_debug['angle_side2'] = angle_side2
                    intersection_debug['angle_side3'] = angle_side3
                    intersection_debug['angle_side4'] = angle_side4
                    intersection_debug['diff_12'] = diff_12
                    intersection_debug['diff_34'] = diff_34
                    intersection_debug['is_parallel_12'] = is_parallel_12
                    intersection_debug['is_parallel_34'] = is_parallel_34
                    intersection_debug['is_x_pattern'] = is_parallel_12 or is_parallel_34

                    # Store debug visualization data
                    debug_info['x_pattern_checks'].append(intersection_debug)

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

    avg_corner_dist = np.mean(corner_distances) if corner_distances else float('inf')
    corner_quality = max(0, 100 - avg_corner_dist * 2)

    x_pattern_count = len(x_pattern_lines)
    is_valid = is_good_angle and x_pattern_count >= 1

    return is_valid, [group1, group2], intersections, corner_quality, angle_diff, x_pattern_count, x_pattern_lines, debug_info

