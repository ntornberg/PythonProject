"""
Visualization utilities for target detection.

All OpenCV drawing, preview windows, and debug visualizations.
Separating visualization from detection logic allows headless batch processing.
"""

import cv2
import numpy as np
from .config import DEFAULT_DISPLAY_SCALE

# Global display scale and center for zooming (can be updated dynamically)
_display_scale = DEFAULT_DISPLAY_SCALE
_view_center = [0.5, 0.5]  # Normalized coordinates [x, y]
_needs_redraw = False      # Signal that view has changed

# Mouse state for panning and zooming
_mouse_state = {
    'dragging': False,
    'last_x': 0,
    'last_y': 0,
    'zoom_sensitivity': 0.2
}
# Track last displayed image size for each window
_window_img_size = {}


def _mouse_zoom_callback(event, x, y, flags, param):
    """OpenCV mouse callback for panning (Left Drag) and zooming (Wheel)."""
    global _display_scale, _view_center, _needs_redraw
    
    window_name = param if isinstance(param, str) else None
    
    if event == cv2.EVENT_LBUTTONDOWN:
        _mouse_state['dragging'] = True
        _mouse_state['last_x'] = x
        _mouse_state['last_y'] = y
        
    elif event == cv2.EVENT_MOUSEMOVE:
        if _mouse_state['dragging']:
            dx = x - _mouse_state['last_x']
            dy = y - _mouse_state['last_y']
            
            # Get window size for proper pan sensitivity
            try:
                rect = cv2.getWindowImageRect(window_name) if window_name else None
                if rect and rect[2] > 0:
                    win_w = rect[2]
                else:
                    win_w = 800
            except:
                win_w = 800
            
            # Pan sensitivity: moving the full window width pans (1/scale) of the view
            # This makes panning feel consistent at any zoom level
            pan_speed = 1.0 / (win_w * _display_scale)
            
            _view_center[0] = max(0.0, min(1.0, _view_center[0] - dx * pan_speed))
            _view_center[1] = max(0.0, min(1.0, _view_center[1] - dy * pan_speed))
            
            _mouse_state['last_x'] = x
            _mouse_state['last_y'] = y
            _needs_redraw = True
            
    elif event == cv2.EVENT_LBUTTONUP:
        _mouse_state['dragging'] = False

    elif event == cv2.EVENT_MOUSEWHEEL:
        # Zoom centered on mouse position
        if flags > 0:
            set_display_scale(_display_scale * 1.2)  # Zoom in
        else:
            set_display_scale(_display_scale / 1.2)  # Zoom out
        _needs_redraw = True


def get_display_scale():
    """Get the current global display scale."""
    return _display_scale


def set_display_scale(scale):
    """Set the global display scale (clamped between 0.5 and 10.0)."""
    global _display_scale, _needs_redraw
    _display_scale = max(0.5, min(10.0, scale))
    _needs_redraw = True
    return _display_scale


def check_redraw():
    """Check if the view needs redrawing due to mouse/keyboard interaction."""
    return _needs_redraw


def reset_redraw():
    """Reset the redraw signal."""
    global _needs_redraw
    _needs_redraw = False


def reset_view():
    """Reset view to default (centered, no zoom)."""
    global _display_scale, _view_center, _needs_redraw
    _display_scale = 1.0
    _view_center = [0.5, 0.5]
    _needs_redraw = True


def show_image(window_name, image, window_type=cv2.WINDOW_NORMAL):
    """Show an image with the current global display scale and view center.
    
    When zoomed in (scale > 1), crops the image to show a detailed view.
    When zoomed out (scale <= 1), shows the full image resized.
    """
    global _window_img_size
    
    # Create window if it doesn't exist
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        cv2.namedWindow(window_name, window_type)
        cv2.setMouseCallback(window_name, _mouse_zoom_callback, param=window_name)

    h, w = image.shape[:2]
    _window_img_size[window_name] = (w, h)
    scale = get_display_scale()
    
    if scale <= 1.0:
        # Zoom out: show full image, scaled down
        new_w = int(w * scale)
        new_h = int(h * scale)
        if new_w > 0 and new_h > 0:
            display_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            display_img = image
    else:
        # Zoom in: crop around view center
        cx, cy = _view_center
        visible_w = int(w / scale)
        visible_h = int(h / scale)
        
        # Ensure minimum visible size
        visible_w = max(10, visible_w)
        visible_h = max(10, visible_h)
        
        # Calculate crop boundaries centered at view_center
        x1 = int(w * cx - visible_w / 2)
        y1 = int(h * cy - visible_h / 2)
        
        # Clamp to image boundaries
        x1 = max(0, min(w - visible_w, x1))
        y1 = max(0, min(h - visible_h, y1))
        x2 = x1 + visible_w
        y2 = y1 + visible_h
        
        crop = image[y1:y2, x1:x2]
        
        # Resize crop to original image size for consistent window size
        if crop.size > 0:
            display_img = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            display_img = image
    
    # Add zoom indicator overlay
    cv2.putText(display_img, f"Zoom: {scale:.1f}x", (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imshow(window_name, display_img)


def draw_shi_tomasi_corners(display, shi_tomasi):
    """Draw Shi-Tomasi corner detection visualization.
    
    Args:
        display: Image to draw on (will be modified)
        shi_tomasi: Result dict from detect_x_pattern()
        
    Returns:
        Modified display image
    """
    if not shi_tomasi.get('has_5_corners'):
        # Draw whatever corners were found
        corners = shi_tomasi.get('corners')
        num_corners = len(corners) if corners is not None else 0
        cv2.putText(display, f"Corners: {num_corners}/5", (5, 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        if corners is not None:
            for corner in corners:
                cx, cy = corner.ravel()
                cv2.circle(display, (int(cx), int(cy)), 4, (0, 0, 255), -1)
        return display

    tl = shi_tomasi['tl']
    tr = shi_tomasi['tr']
    bl = shi_tomasi['bl']
    br = shi_tomasi['br']
    mid = shi_tomasi['mid']

    # Draw the 4 corner points with labels
    cv2.circle(display, (int(tl[0]), int(tl[1])), 6, (0, 0, 255), -1)  # Red - TL
    cv2.putText(display, "TL", (int(tl[0])+8, int(tl[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    cv2.circle(display, (int(tr[0]), int(tr[1])), 6, (0, 255, 0), -1)  # Green - TR
    cv2.putText(display, "TR", (int(tr[0])+8, int(tr[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    cv2.circle(display, (int(bl[0]), int(bl[1])), 6, (255, 0, 0), -1)  # Blue - BL
    cv2.putText(display, "BL", (int(bl[0])+8, int(bl[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

    cv2.circle(display, (int(br[0]), int(br[1])), 6, (255, 0, 255), -1)  # Magenta - BR
    cv2.putText(display, "BR", (int(br[0])+8, int(br[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

    cv2.circle(display, (int(mid[0]), int(mid[1])), 6, (0, 255, 255), -1)  # Yellow - MID
    cv2.putText(display, "MID", (int(mid[0])+8, int(mid[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    # Draw edges - color based on parallel check
    sides_parallel = shi_tomasi.get('sides_parallel', False)
    edge_color = (0, 255, 0) if sides_parallel else (0, 0, 255)

    cv2.line(display, (int(tl[0]), int(tl[1])), (int(tr[0]), int(tr[1])), edge_color, 2)  # Top
    cv2.line(display, (int(bl[0]), int(bl[1])), (int(br[0]), int(br[1])), edge_color, 2)  # Bottom
    cv2.line(display, (int(tl[0]), int(tl[1])), (int(bl[0]), int(bl[1])), edge_color, 2)  # Left
    cv2.line(display, (int(tr[0]), int(tr[1])), (int(br[0]), int(br[1])), edge_color, 2)  # Right

    # Draw diagonals
    diag_intersect = shi_tomasi.get('diagonals_intersect_at_mid', False)
    diag_color = (0, 255, 0) if diag_intersect else (0, 165, 255)

    cv2.line(display, (int(tl[0]), int(tl[1])), (int(br[0]), int(br[1])), diag_color, 1)  # TL -> BR
    cv2.line(display, (int(tr[0]), int(tr[1])), (int(bl[0]), int(bl[1])), diag_color, 1)  # TR -> BL

    # Draw computed intersection point
    diag_inter = shi_tomasi.get('diag_intersection')
    if diag_inter:
        cv2.circle(display, (int(diag_inter[0]), int(diag_inter[1])), 4, (255, 255, 255), -1)

    # Add text info
    y_text = 15
    parallel_diff_tb = shi_tomasi.get('parallel_diff_tb', 0)
    parallel_diff_lr = shi_tomasi.get('parallel_diff_lr', 0)
    diag_to_mid = shi_tomasi.get('diag_to_mid_dist', 0)

    cv2.putText(display, f"TB parallel: {parallel_diff_tb:.1f}deg", (5, y_text),
               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if parallel_diff_tb < 20 else (0, 0, 255), 1)
    y_text += 15
    cv2.putText(display, f"LR parallel: {parallel_diff_lr:.1f}deg", (5, y_text),
               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if parallel_diff_lr < 20 else (0, 0, 255), 1)
    y_text += 15
    cv2.putText(display, f"Diag->Mid: {diag_to_mid:.1f}px", (5, y_text),
               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if diag_to_mid < 15 else (0, 165, 255), 1)
    y_text += 15

    is_valid = shi_tomasi.get('is_valid_x_pattern', False)
    cv2.putText(display, f"Valid: {'YES' if is_valid else 'NO'}", (5, y_text),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if is_valid else (0, 0, 255), 1)

    return display


def create_metrics_panel(roi_data, detections, panel_width=300):
    """Create a scrollable metrics panel for ROI visualization.
    
    Args:
        roi_data: Dict with shi_tomasi results and other ROI info
        detections: List of detection dicts
        panel_width: Width of the panel in pixels
        
    Returns:
        numpy array containing the metrics panel image
    """
    shi_tomasi = roi_data.get('shi_tomasi', {})
    candidate_height = len(detections) * 200
    total_content_height = 400 + candidate_height

    metrics_panel = np.zeros((total_content_height, panel_width, 3), dtype=np.uint8)
    metrics_panel[:] = (40, 40, 40)

    line_height = 22
    y_pos = 30
    i = roi_data.get('index', 0)
    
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
        # Parallel check results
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

    # Detection details section
    cv2.putText(metrics_panel, "=== All Candidates ===", (10, y_pos),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    y_pos += line_height + 5

    for det_idx, rd in enumerate(detections):
        ar = float(rd['w']) / rd['h'] if rd['h'] > 0 else 0
        ext = rd.get('extent', 0)
        sol = rd.get('solidity', 0)

        # Color code by vertex count
        if rd['vertices'] == 4:
            det_color = (0, 255, 0)
            status = "[PASS]"
        elif rd['vertices'] == 3:
            det_color = (0, 255, 255)
            status = "[3V]"
        else:
            det_color = (128, 128, 128)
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

        parallel_color = (0, 255, 0) if rd.get('has_parallel', False) else (0, 0, 255)
        cv2.putText(metrics_panel, f"  Has Parallel: {rd.get('has_parallel', 'N/A')}", (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, parallel_color, 1)
        y_pos += line_height + 10

    # Crop to actual content
    actual_height = y_pos + 20
    return metrics_panel[:actual_height, :]


def draw_first_pass_overlay(display, frame_number, frames_processed, num_detections, yolo_count=0):
    """Draw info overlay on first pass frame.
    
    Args:
        display: Image to draw on
        frame_number: Current GPS frame number
        frames_processed: Total frames processed so far
        num_detections: Number of classical detections in this frame
        yolo_count: Number of YOLO detections in this frame
        
    Returns:
        Modified display image
    """
    text = f"GPS Frame: {frame_number} | Processed: {frames_processed} | Classical: {num_detections}"
    if yolo_count > 0:
        text += f" | YOLO: {yolo_count}"
    cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return display


def draw_detection_info_box(display, det, det_idx):
    """Draw info box with detection metrics near the detection.
    
    Args:
        display: Image to draw on
        det: Detection dict with x, y, w, h, area, vertices, etc.
        det_idx: Detection index (0-based)
        
    Returns:
        Modified display image
    """
    x, y, w, h = det['x'], det['y'], det['w'], det['h']
    area = det['area']
    vertices = det['vertices']
    circularity = det.get('circularity', 0)
    extent = det.get('extent', 0)
    solidity = det.get('solidity', 0)
    aspect_ratio = float(w) / h if h > 0 else 0

    info_x = x + w + 5
    info_y = y

    # Background box
    cv2.rectangle(display, (info_x, info_y), (info_x + 150, info_y + 105), (0, 0, 0), -1)
    cv2.rectangle(display, (info_x, info_y), (info_x + 150, info_y + 105), (0, 255, 0), 1)

    # Text lines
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

    return display


def draw_refined_detection(frame, det):
    """Draw a refined detection on the frame with center marker.
    
    Args:
        frame: Image to draw on
        det: Refined detection dict with x, y, w, h, center_x, center_y
        
    Returns:
        Modified frame image
    """
    cv2.rectangle(frame, (det['x'], det['y']),
                 (det['x'] + det['w'], det['y'] + det['h']), (0, 255, 0), 2)
    
    # Draw X intersection (Shi-Tomasi center)
    if 'center_x' in det and 'center_y' in det:
        cv2.drawMarker(frame, (det['center_x'], det['center_y']),
                      (0, 0, 255), cv2.MARKER_CROSS, 20, 3)
        cv2.circle(frame, (det['center_x'], det['center_y']), 5, (0, 255, 255), -1)
    
    cv2.putText(frame, f"A:{det['area']}", (det['x'], det['y'] - 5),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    return frame


class ScrollableROIViewer:
    """Handles scrollable ROI windows with keyboard controls."""
    
    def __init__(self, roi_data_list, visible_height=700):
        """Initialize the viewer.
        
        Args:
            roi_data_list: List of ROI data dicts
            visible_height: Height of visible window area
        """
        self.roi_data_list = roi_data_list
        self.visible_height = visible_height
        
    def setup_windows(self):
        """Create OpenCV windows for each ROI."""
        for roi_data in self.roi_data_list:
            i = roi_data['index']
            cv2.namedWindow(f'ROI {i+1}', cv2.WINDOW_NORMAL)
            cv2.namedWindow(f'ROI {i+1} Corners', cv2.WINDOW_NORMAL)
            cv2.namedWindow(f'ROI {i+1} Binary', cv2.WINDOW_NORMAL)
    
    def update_display(self, roi_data):
        """Update the display for a single ROI."""
        i = roi_data['index']
        metrics_panel = roi_data.get('metrics_panel')
        if metrics_panel is None:
            return

        visible_height = roi_data.get('visible_height', self.visible_height)
        scroll_pos = roi_data.get('scroll_pos', 0)
        scroll_max = roi_data.get('scroll_max', 0)
        panel_width = roi_data.get('panel_width', 300)
        roi_scaled = roi_data.get('roi_scaled')

        if roi_scaled is None:
            return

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

        # Add scroll and scale indicator
        scale = get_display_scale()
        cx, cy = _view_center
        indicator_text = f"[Zoom: {scale:.2f}x] [Pos: {cx:.2f},{cy:.2f}]"
        if scroll_max > 0:
            indicator_text += f" [Scroll: {scroll_pos}/{scroll_max}] Use W/X keys"
        
        cv2.putText(combined, indicator_text, (10, panel_height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1)

        show_image(f'ROI {i+1}', combined)
    
    def handle_scroll(self, key, scroll_step=50):
        """Handle scroll key presses.
        
        Args:
            key: Key code from cv2.waitKey()
            scroll_step: Pixels to scroll per key press
            
        Returns:
            True if a scroll happened, False otherwise
        """
        needs_update = False
        
        if key == ord('w') or key == ord('W'):  # Scroll up
            for roi_data in self.roi_data_list:
                if roi_data.get('scroll_max', 0) > 0:
                    roi_data['scroll_pos'] = max(0, roi_data['scroll_pos'] - scroll_step)
                    needs_update = True
        elif key == ord('x') or key == ord('X'):  # Scroll down
            for roi_data in self.roi_data_list:
                if roi_data.get('scroll_max', 0) > 0:
                    roi_data['scroll_pos'] = min(roi_data['scroll_max'], roi_data['scroll_pos'] + scroll_step)
                    needs_update = True
        
        if needs_update:
            for roi_data in self.roi_data_list:
                self.update_display(roi_data)
        
        return needs_update
    
    def close_windows(self):
        """Close all ROI windows."""
        for roi_data in self.roi_data_list:
            i = roi_data['index']
            try:
                cv2.destroyWindow(f'ROI {i+1}')
                cv2.destroyWindow(f'ROI {i+1} Corners')
                cv2.destroyWindow(f'ROI {i+1} Binary')
            except:
                pass
