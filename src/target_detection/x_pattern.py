"""
X-Pattern Detection using Shi-Tomasi Corner Detection.

Validates that detected shapes form the expected X-pattern marker:
- 4 corners forming a quadrilateral
- 1 center point at diagonal intersection
- Opposite sides must be parallel
- Diagonals must intersect at the center
"""

import cv2
import numpy as np

from .config import PARALLEL_THRESHOLD_DEG, DIAGONAL_MID_THRESHOLD_PX


def line_intersection(p1, p2, p3, p4):
    """Find intersection point of line p1-p2 and line p3-p4.
    
    Args:
        p1, p2: Points defining first line
        p3, p4: Points defining second line
        
    Returns:
        Tuple (x, y) of intersection point, or None if lines are parallel
    """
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


def check_parallel_edges(tl, tr, bl, br, threshold_deg=PARALLEL_THRESHOLD_DEG):
    """Check if opposite edges of quadrilateral are parallel.
    
    Args:
        tl, tr, bl, br: Corner points (top-left, top-right, bottom-left, bottom-right)
        threshold_deg: Maximum angle difference for sides to be considered parallel
        
    Returns:
        Dict with parallel_diff_tb, parallel_diff_lr, sides_parallel
    """
    # Top edge (tl -> tr) vs Bottom edge (bl -> br)
    top_angle = np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0]))
    bottom_angle = np.degrees(np.arctan2(br[1] - bl[1], br[0] - bl[0]))
    parallel_diff_tb = abs(top_angle - bottom_angle)
    if parallel_diff_tb > 90:
        parallel_diff_tb = 180 - parallel_diff_tb

    # Left edge (tl -> bl) vs Right edge (tr -> br)
    left_angle = np.degrees(np.arctan2(bl[1] - tl[1], bl[0] - tl[0]))
    right_angle = np.degrees(np.arctan2(br[1] - tr[1], br[0] - tr[0]))
    parallel_diff_lr = abs(left_angle - right_angle)
    if parallel_diff_lr > 90:
        parallel_diff_lr = 180 - parallel_diff_lr

    sides_parallel = (
        parallel_diff_tb < threshold_deg and
        parallel_diff_lr < threshold_deg
    )

    return {
        'parallel_diff_tb': parallel_diff_tb,
        'parallel_diff_lr': parallel_diff_lr,
        'sides_parallel': sides_parallel
    }


def check_diagonal_intersection(tl, tr, bl, br, mid, threshold_px=DIAGONAL_MID_THRESHOLD_PX):
    """Check if diagonals intersect at the detected midpoint.
    
    Args:
        tl, tr, bl, br: Corner points
        mid: Detected center point
        threshold_px: Maximum distance from intersection to midpoint
        
    Returns:
        Dict with diag_intersection, diag_to_mid_dist, diagonals_intersect_at_mid
    """
    diag_intersection = line_intersection(tl, br, tr, bl)
    
    result = {
        'diag_intersection': diag_intersection,
        'diag_to_mid_dist': None,
        'diagonals_intersect_at_mid': False
    }

    if diag_intersection is not None:
        diag_to_mid_dist = np.sqrt(
            (diag_intersection[0] - mid[0])**2 + 
            (diag_intersection[1] - mid[1])**2
        )
        result['diag_to_mid_dist'] = diag_to_mid_dist
        result['diagonals_intersect_at_mid'] = diag_to_mid_dist < threshold_px

    return result


def identify_corners(pts):
    """Identify corner positions (TL, TR, BL, BR, MID) from 5 detected points.
    
    Args:
        pts: Array of 5 points, shape (5, 2)
        
    Returns:
        Dict with tl, tr, bl, br, mid arrays, or None if corners aren't unique
    """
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

    # All 4 corner indices must be unique (leaving exactly 1 for mid)
    if len(remaining) != 1:
        return None

    mid_idx = remaining.pop()

    return {
        'tl': pts[tl_idx],
        'tr': pts[tr_idx],
        'bl': pts[bl_idx],
        'br': pts[br_idx],
        'mid': pts[mid_idx]
    }


def detect_x_pattern(gray_roi, max_corners=5, quality_level=0.1, min_distance=10):
    """Detect X-pattern using Shi-Tomasi corner detection.
    
    Looks for exactly 5 corners (4 quadrilateral corners + 1 center intersection)
    and validates the geometric properties of an X-pattern marker.
    
    Args:
        gray_roi: Grayscale ROI image
        max_corners: Maximum corners to detect (should be 5)
        quality_level: Shi-Tomasi quality threshold
        min_distance: Minimum distance between corners
        
    Returns:
        Dict with detection results:
            - corners: Raw corner array from goodFeaturesToTrack
            - has_5_corners: Whether exactly 5 corners were found
            - tl, tr, bl, br, mid: Corner positions (or None)
            - sides_parallel, parallel_diff_tb, parallel_diff_lr
            - diagonals_intersect_at_mid, diag_intersection, diag_to_mid_dist
            - is_valid_x_pattern: Final validation result
    """
    corners = cv2.goodFeaturesToTrack(
        gray_roi, 
        maxCorners=max_corners, 
        qualityLevel=quality_level, 
        minDistance=min_distance
    )

    # Initialize result with defaults
    result = {
        'corners': corners,
        'has_5_corners': False,
        'tl': None, 'tr': None, 'bl': None, 'br': None, 'mid': None,
        'sides_parallel': False,
        'parallel_diff_tb': None,
        'parallel_diff_lr': None,
        'diagonals_intersect_at_mid': False,
        'diag_intersection': None,
        'diag_to_mid_dist': None,
        'is_valid_x_pattern': False
    }

    if corners is None or len(corners) != 5:
        return result

    pts = corners.reshape(-1, 2)
    
    # Identify corners by position
    corner_ids = identify_corners(pts)
    if corner_ids is None:
        return result

    result['has_5_corners'] = True
    result['tl'] = corner_ids['tl']
    result['tr'] = corner_ids['tr']
    result['bl'] = corner_ids['bl']
    result['br'] = corner_ids['br']
    result['mid'] = corner_ids['mid']

    # Check parallel edges
    parallel_result = check_parallel_edges(
        corner_ids['tl'], corner_ids['tr'], 
        corner_ids['bl'], corner_ids['br']
    )
    result.update(parallel_result)

    # Check diagonal intersection
    diag_result = check_diagonal_intersection(
        corner_ids['tl'], corner_ids['tr'],
        corner_ids['bl'], corner_ids['br'],
        corner_ids['mid']
    )
    result.update(diag_result)

    # Final validation
    result['is_valid_x_pattern'] = (
        result['sides_parallel'] and 
        result['diagonals_intersect_at_mid']
    )

    return result


def get_rejection_reason(result, detections):
    """Get human-readable reason for X-pattern rejection.
    
    Args:
        result: X-pattern detection result dict
        detections: List of contour detections
        
    Returns:
        String describing why pattern was rejected, or None if valid
    """
    if not detections:
        return "No contours detected"
    
    has_4vertex = any(d['vertices'] == 4 for d in detections)
    
    if not has_4vertex:
        best_v = max(d['vertices'] for d in detections)
        return f"No 4-vertex shapes (best: {best_v}V)"
    
    if not result['has_5_corners']:
        num_corners = len(result['corners']) if result['corners'] is not None else 0
        return f"Need 5 corners, found {num_corners}"
    
    if not result['sides_parallel']:
        return (f"Sides not parallel "
                f"(TB:{result['parallel_diff_tb']:.1f}° "
                f"LR:{result['parallel_diff_lr']:.1f}°)")
    
    if not result['diagonals_intersect_at_mid']:
        return f"Diagonals don't meet at mid (dist:{result['diag_to_mid_dist']:.1f}px)"
    
    return None  # Valid pattern
