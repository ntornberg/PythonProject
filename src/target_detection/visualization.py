"""
Visualization utilities for target detection.

All OpenCV drawing, preview windows, and debug visualizations.
Separating visualization from detection logic allows headless batch processing.
"""

import cv2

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
            except Exception:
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
