"""
Shared detection utilities for first and second pass processing
"""

import cv2
import numpy as np


def angle_between_vectors(v1, v2):
    """Calculate angle between two vectors"""
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = np.sqrt(v1[0] ** 2 + v1[1] ** 2)
    mag2 = np.sqrt(v2[0] ** 2 + v2[1] ** 2)
    if mag1 == 0 or mag2 == 0:
        return 180
    cos_angle = dot / (mag1 * mag2)
    cos_angle = max(-1, min(1, cos_angle))  # Clamp for numerical stability
    return np.degrees(np.arccos(abs(cos_angle)))


def has_parallel_edges(approx, tolerance=15):
    """Check if shape has parallel edges"""
    points = approx.reshape(-1, 2)
    n = len(points)

    for i in range(n):
        edge1 = points[(i + 1) % n] - points[i]
        for j in range(i + 2, n):
            if (j + 1) % n == i:  # Skip adjacent edges
                continue
            edge2 = points[(j + 1) % n] - points[j]
            angle = angle_between_vectors(edge1, edge2)
            if angle < tolerance:
                return True
    return False


def process_frame(frame, params):
    """
    Process a frame and return detections and visualization data

    params dict should contain:
        blur_size, k_size, open_k_size, alpha, thresh_val,
        min_area, max_area, max_circularity, parallel_tolerance
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Median blur
    blur_size = params.get('blur_size', 3)
    blur_size = max(3, blur_size if blur_size % 2 != 0 else blur_size + 1)
    blur = cv2.medianBlur(gray, blur_size)

    # Morphological Gradient
    k_size = params.get('k_size', 3)
    k_size = max(3, k_size if k_size % 2 != 0 else k_size + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    gradient = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, kernel)

    # Morphological opening to clean noise
    open_k_size = params.get('open_k_size', 2)
    open_k_size = max(2, open_k_size)
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_k_size, open_k_size))
    gradient_clean = cv2.morphologyEx(gradient, cv2.MORPH_OPEN, clean_kernel)

    # Boost contrast
    alpha = params.get('alpha', 4)
    boosted_gradient = cv2.convertScaleAbs(gradient_clean, alpha=alpha, beta=0)

    # Threshold the gradient
    thresh_val = params.get('thresh_val', 220)
    _, binary = cv2.threshold(boosted_gradient, thresh_val, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Get filter params
    min_area = params.get('min_area', 60)
    max_area = params.get('max_area', 2000)
    min_extent = params.get('min_extent', 0.4)
    max_extent = params.get('max_extent', 0.65)
    parallel_tolerance = params.get('parallel_tolerance', 15)

    # Results
    detections = []
    rejected_area_contours = []
    rejected_extent_contours = []
    rejected_vertices_contours = []
    rejected_parallel_contours = []
    passed_contours = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter by area
        if area < min_area or area > max_area:
            rejected_area_contours.append((cnt, area))
            continue

        # Get bounding rect for extent calculation
        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = w * h

        # Calculate extent (ratio of contour area to bounding rect area)
        # Triangle/bowtie shapes: ~0.4-0.65
        # Circle: ~0.78
        # Square: ~1.0
        extent = float(area) / rect_area if rect_area > 0 else 0

        # Filter by extent - keep triangle/bowtie shapes
        if extent < min_extent or extent > max_extent:
            rejected_extent_contours.append((cnt, extent))
            continue

        # Compute convex hull
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue

        # Calculate circularity (for info, not filtering)
        perimeter = cv2.arcLength(hull, True)
        if perimeter == 0:
            continue
        circularity = (4 * np.pi * hull_area) / (perimeter * perimeter)

        # Calculate solidity (ratio of contour area to convex hull area)
        # Values close to 1.0 mean convex shape, lower values mean indentations
        solidity = float(area) / hull_area if hull_area > 0 else 0

        # Approximate the hull to get vertices
        # Approximate the hull to get vertices
        epsilon = 0.02 * cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, epsilon, True)

        # Need at least 4 points
        if len(approx) < 4:
            rejected_vertices_contours.append((hull, len(approx)))
            continue

        # Check for parallel edges
        if not has_parallel_edges(approx, parallel_tolerance):
            rejected_parallel_contours.append((hull, len(approx)))
            continue

        # Passed all filters
        detection = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "area": int(area),
            "vertices": len(approx),
            "circularity": round(circularity, 3),
            "extent": round(extent, 3),
            "solidity": round(solidity, 3)
        }
        detections.append(detection)
        passed_contours.append((hull, approx, detection))

    # Return all data for visualization
    return {
        'detections': detections,
        'passed_contours': passed_contours,
        'rejected_area': rejected_area_contours,
        'rejected_extent': rejected_extent_contours,
        'rejected_vertices': rejected_vertices_contours,
        'rejected_parallel': rejected_parallel_contours,
        'gray': gray,
        'blur': blur,
        'gradient': gradient,
        'gradient_clean': gradient_clean,
        'boosted_gradient': boosted_gradient,
        'binary': binary
    }


def draw_detections(frame, result, show_rejected=True):
    """Draw detections and rejected contours on frame"""
    display = frame.copy()

    if show_rejected:
        # Draw rejected by area (red)
        for cnt, area in result['rejected_area']:
            cv2.drawContours(display, [cnt], 0, (0, 0, 255), 1)

        # Draw rejected by extent (magenta)
        for cnt, ext in result['rejected_extent']:
            cv2.drawContours(display, [cnt], 0, (255, 0, 255), 1)

        # Draw rejected by vertices (gray)
        for hull, verts in result['rejected_vertices']:
            cv2.drawContours(display, [hull], 0, (128, 128, 128), 1)

        # Draw rejected by parallel (orange)
        for hull, verts in result['rejected_parallel']:
            cv2.drawContours(display, [hull], 0, (0, 128, 255), 1)

    # Draw passed detections (green)
    for hull, approx, det in result['passed_contours']:
        cv2.drawContours(display, [hull], 0, (0, 255, 0), 2)
        cv2.putText(display, f"V:{det['vertices']} E:{det['extent']:.2f} S:{det['solidity']:.2f}",
                   (det['x'], det['y'] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    return display


def get_params_from_trackbars(window_name='Tuning'):
    """Get all parameters from trackbars"""
    return {
        'thresh_val': cv2.getTrackbarPos('Threshold', window_name),
        'k_size': cv2.getTrackbarPos('KernelSize', window_name),
        'alpha': cv2.getTrackbarPos('Alpha(Boost)', window_name),
        'min_area': cv2.getTrackbarPos('MinArea', window_name),
        'max_area': cv2.getTrackbarPos('MaxArea', window_name),
        'open_k_size': cv2.getTrackbarPos('OpenKernel', window_name),
        'blur_size': cv2.getTrackbarPos('BlurSize', window_name),
        'min_extent': cv2.getTrackbarPos('MinExtent', window_name) / 100.0,
        'max_extent': cv2.getTrackbarPos('MaxExtent', window_name) / 100.0,
        'parallel_tolerance': 15
    }


def create_trackbars(window_name='Tuning'):
    """Create all trackbars for tuning"""
    def nothing(x): pass

    cv2.namedWindow(window_name)
    cv2.createTrackbar('Threshold', window_name, 220, 255, nothing)
    cv2.createTrackbar('KernelSize', window_name, 3, 50, nothing)
    cv2.createTrackbar('Alpha(Boost)', window_name, 4, 10, nothing)
    cv2.createTrackbar('MinArea', window_name, 60, 5000, nothing)
    cv2.createTrackbar('MaxArea', window_name, 2000, 10000, nothing)
    cv2.createTrackbar('OpenKernel', window_name, 2, 10, nothing)
    cv2.createTrackbar('BlurSize', window_name, 3, 15, nothing)
    cv2.createTrackbar('MinExtent', window_name, 40, 100, nothing)  # 0.40 default
    cv2.createTrackbar('MaxExtent', window_name, 65, 100, nothing)  # 0.65 default


def show_all_visualizations(result, frame, prefix=''):
    """Show all debug visualizations"""
    cv2.imshow(f'{prefix}Grayscale', result['gray'])
    cv2.imshow(f'{prefix}Median Blur', result['blur'])
    cv2.imshow(f'{prefix}Gradient', result['gradient'])
    cv2.imshow(f'{prefix}Gradient Cleaned', result['gradient_clean'])
    cv2.imshow(f'{prefix}Boosted Gradient', result['boosted_gradient'])
    cv2.imshow(f'{prefix}Binary Threshold', result['binary'])

    # Rejected visualizations
    rejected_area = frame.copy()
    for cnt, area in result['rejected_area']:
        cv2.drawContours(rejected_area, [cnt], 0, (0, 0, 255), 1)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.putText(rejected_area, f"A:{int(area)}", (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
    cv2.imshow(f'{prefix}Rejected: Area', rejected_area)

    rejected_extent = frame.copy()
    for cnt, ext in result['rejected_extent']:
        cv2.drawContours(rejected_extent, [cnt], 0, (255, 0, 255), 1)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.putText(rejected_extent, f"E:{ext:.2f}", (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)
    cv2.imshow(f'{prefix}Rejected: Extent', rejected_extent)

    hulls_display = frame.copy()
    for hull, verts in result['rejected_vertices']:
        cv2.drawContours(hulls_display, [hull], 0, (128, 128, 128), 1)
    for hull, verts in result['rejected_parallel']:
        cv2.drawContours(hulls_display, [hull], 0, (0, 128, 255), 1)
    for hull, approx, det in result['passed_contours']:
        cv2.drawContours(hulls_display, [hull], 0, (0, 255, 0), 2)
    cv2.imshow(f'{prefix}Convex Hulls', hulls_display)


def process_frame_second_pass(frame, params):
    """
    Process a frame for second pass - more lenient, returns ALL candidates with metrics.
    No extent filtering - just area filter to remove noise.
    All candidates are returned with their metrics for later filtering.

    params dict should contain:
        blur_size, k_size, open_k_size, alpha, thresh_val,
        min_area, max_area
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Median blur
    blur_size = params.get('blur_size', 3)
    blur_size = max(3, blur_size if blur_size % 2 != 0 else blur_size + 1)
    blur = cv2.medianBlur(gray, blur_size)

    # Morphological Gradient
    k_size = params.get('k_size', 3)
    k_size = max(3, k_size if k_size % 2 != 0 else k_size + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    gradient = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, kernel)

    # Morphological opening to clean noise
    open_k_size = params.get('open_k_size', 2)
    open_k_size = max(2, open_k_size)
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_k_size, open_k_size))
    gradient_clean = cv2.morphologyEx(gradient, cv2.MORPH_OPEN, clean_kernel)

    # Boost contrast
    alpha = params.get('alpha', 4)
    boosted_gradient = cv2.convertScaleAbs(gradient_clean, alpha=alpha, beta=0)

    # Threshold the gradient
    thresh_val = params.get('thresh_val', 220)
    _, binary = cv2.threshold(boosted_gradient, thresh_val, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Get filter params - only use area for basic noise filter
    min_area = params.get('min_area', 60)  # Lower threshold for second pass
    max_area = params.get('max_area', 5000)  # Higher threshold for second pass

    # Results - track all candidates
    all_candidates = []
    rejected_area_contours = []
    passed_contours = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Only filter by area (basic noise filter)
        if area < min_area or area > max_area:
            rejected_area_contours.append((cnt, area))
            continue

        # Get bounding rect
        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = w * h

        # Calculate ALL metrics (no filtering)
        extent = float(area) / rect_area if rect_area > 0 else 0
        aspect_ratio = float(w) / h if h > 0 else 0

        # Compute convex hull
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue

        # Calculate circularity
        perimeter = cv2.arcLength(hull, True)
        if perimeter == 0:
            continue
        circularity = (4 * np.pi * hull_area) / (perimeter * perimeter)

        # Calculate solidity
        solidity = float(area) / hull_area if hull_area > 0 else 0

        # Approximate the hull to get vertices
        epsilon = 0.02 * cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, epsilon, True)

        # Check for parallel edges
        parallel_tolerance = params.get('parallel_tolerance', 15)
        has_parallel = has_parallel_edges(approx, parallel_tolerance)

        # Create detection with ALL metrics
        detection = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "area": int(area),
            "hull_area": int(hull_area),
            "vertices": len(approx),
            "circularity": round(circularity, 3),
            "extent": round(extent, 3),
            "solidity": round(solidity, 3),
            "aspect_ratio": round(aspect_ratio, 3),
            "has_parallel": has_parallel
        }

        all_candidates.append(detection)
        passed_contours.append((hull, approx, detection))

    # Return all data for visualization
    return {
        'detections': all_candidates,  # All candidates (not filtered by extent/vertices)
        'passed_contours': passed_contours,
        'rejected_area': rejected_area_contours,
        'rejected_extent': [],  # Not used in second pass
        'rejected_vertices': [],  # Not used in second pass
        'rejected_parallel': [],  # Not used in second pass
        'gray': gray,
        'blur': blur,
        'gradient': gradient,
        'gradient_clean': gradient_clean,
        'boosted_gradient': boosted_gradient,
        'binary': binary
    }


def draw_detections_second_pass(frame, result, show_rejected=True):
    """Draw detections for second pass with color coding based on metrics"""
    display = frame.copy()

    if show_rejected:
        # Draw rejected by area (red)
        for cnt, area in result['rejected_area']:
            cv2.drawContours(display, [cnt], 0, (0, 0, 255), 1)

    # Draw all candidates with color coding
    for hull, approx, det in result['passed_contours']:
        # Color based on vertex count
        if det['vertices'] == 4:
            color = (0, 255, 0)  # Green - 4 vertices (good)
            thickness = 2
        elif det['vertices'] == 3:
            color = (0, 255, 255)  # Yellow - 3 vertices
            thickness = 1
        elif det['vertices'] > 4:
            color = (255, 165, 0)  # Orange - more than 4 vertices
            thickness = 1
        else:
            color = (128, 128, 128)  # Gray - less than 3 vertices
            thickness = 1

        cv2.drawContours(display, [hull], 0, color, thickness)

        # Show key metrics
        label = f"V:{det['vertices']} E:{det['extent']:.2f} S:{det['solidity']:.2f}"
        cv2.putText(display, label, (det['x'], det['y'] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    return display


