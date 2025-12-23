"""
Visualization utilities for target detection.

All OpenCV drawing, preview windows, and debug visualizations.
Separating visualization from detection logic allows headless batch processing.
"""

import cv2
import numpy as np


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


def draw_first_pass_overlay(display, frame_number, frames_processed, num_detections):
    """Draw info overlay on first pass frame.
    
    Args:
        display: Image to draw on
        frame_number: Current GPS frame number
        frames_processed: Total frames processed so far
        num_detections: Number of detections in this frame
        
    Returns:
        Modified display image
    """
    cv2.putText(display, 
               f"GPS Frame: {frame_number} | Processed: {frames_processed} | Detections: {num_detections}",
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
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

        # Add scroll indicator
        if scroll_max > 0:
            indicator_text = f"[Scroll: {scroll_pos}/{scroll_max}] Use W/X keys"
            cv2.putText(combined, indicator_text, (roi_scaled_display.shape[1] + 10, panel_height - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1)

        cv2.imshow(f'ROI {i+1}', combined)
    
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
