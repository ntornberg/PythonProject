"""
Optical Flow tracker using Lucas-Kanade sparse point tracking.

Works by:
1. Finding good features to track inside the detection box (Shi-Tomasi corners)
2. Tracking those points between frames using optical flow
3. Computing median translation to move the bounding box
4. More robust than template matching for motion-heavy sequences

Ideal for tracking targets across frames where template matching fails.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional

# Line profiler decorator (no-op if not profiling)
import builtins
profile = getattr(builtins, "profile", lambda f: f)


class OptFlowTrack:
    """Single tracked object using Lucas-Kanade optical flow."""
    
    _id_counter = 0
    
    def __init__(self, frame_gray: np.ndarray, bbox: Tuple[int, int, int, int], 
                 max_corners: int = 20, quality_level: float = 0.3, min_distance: int = 7):
        """
        Args:
            frame_gray: Grayscale frame for initial feature detection
            bbox: (x, y, w, h) bounding box
            max_corners: Maximum number of points to track
            quality_level: Quality for Shi-Tomasi corner detection
            min_distance: Minimum distance between detected corners
        """
        OptFlowTrack._id_counter += 1
        self.track_id = OptFlowTrack._id_counter
        
        self.x, self.y, self.w, self.h = bbox
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        
        # Trail for visualization
        self.trail = [(self.x + self.w // 2, self.y + self.h // 2)]
        self.confidence = 1.0
        self.frames_since_update = 0
        self.lost = False
        
        # Store previous frame for optical flow
        self.prev_gray = frame_gray.copy()
        
        # Find initial points to track inside the bbox
        self.points = self._find_points_in_box(frame_gray)
        
        # LK optical flow parameters
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
    
    def _find_points_in_box(self, frame_gray: np.ndarray) -> Optional[np.ndarray]:
        """Find good features to track inside the bounding box."""
        h, w = frame_gray.shape[:2]
        
        # Ensure bbox is within bounds
        x1 = max(0, self.x)
        y1 = max(0, self.y)
        x2 = min(w, self.x + self.w)
        y2 = min(h, self.y + self.h)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Extract ROI
        roi = frame_gray[y1:y2, x1:x2]
        
        # Find good features to track
        points = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance
        )
        
        if points is None or len(points) < 4:
            return None
        
        # Convert from ROI coords to frame coords
        points = points.reshape(-1, 2)
        points[:, 0] += x1
        points[:, 1] += y1
        
        return points.reshape(-1, 1, 2).astype(np.float32)
    
    @profile
    def update(self, frame_gray: np.ndarray, min_points: int = 4) -> bool:
        """
        Track points using optical flow and update bounding box.
        
        Args:
            frame_gray: Grayscale frame
            min_points: Minimum tracked points to consider valid
            
        Returns:
            True if tracking succeeded, False otherwise
        """
        h, w = frame_gray.shape[:2]
        
        if self.points is None or len(self.points) < min_points:
            self.frames_since_update += 1
            self._try_reinitialize(frame_gray)
            return False
        
        # Calculate optical flow
        new_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, frame_gray, self.points, None, **self.lk_params
        )
        
        if new_points is None:
            self.frames_since_update += 1
            return False
        
        # Select good points (status == 1)
        status = status.flatten()
        good_old = self.points[status == 1]
        good_new = new_points[status == 1]
        
        if len(good_new) < min_points:
            self.frames_since_update += 1
            self._try_reinitialize(frame_gray)
            return False
        
        # Calculate median translation
        movements = good_new.reshape(-1, 2) - good_old.reshape(-1, 2)
        median_movement = np.median(movements, axis=0)
        
        # Update bounding box position
        dx, dy = median_movement
        self.x = int(self.x + dx)
        self.y = int(self.y + dy)
        
        # Check if track hit screen edge (mark as lost)
        edge_margin = 10
        if (self.x <= edge_margin or self.y <= edge_margin or 
            self.x + self.w >= w - edge_margin or self.y + self.h >= h - edge_margin):
            self.lost = True
            return False
        
        # Update trail
        cx, cy = self.x + self.w // 2, self.y + self.h // 2
        self.trail.append((cx, cy))
        if len(self.trail) > 50:
            self.trail = self.trail[-50:]
        
        # Update tracked points (use the new positions)
        self.points = good_new.reshape(-1, 1, 2)
        
        # Calculate confidence based on how many points survived
        self.confidence = len(good_new) / self.max_corners
        
        # Store current frame for next iteration
        self.prev_gray = frame_gray.copy()
        
        self.frames_since_update = 0
        return True
    
    def _try_reinitialize(self, frame_gray: np.ndarray):
        """Try to find new points in current bbox position."""
        new_points = self._find_points_in_box(frame_gray)
        if new_points is not None and len(new_points) >= 4:
            self.points = new_points
            self.prev_gray = frame_gray.copy()
    
    def reinitialize(self, frame_gray: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None):
        """
        Reinitialize tracking with new detection.
        
        Args:
            frame_gray: Current grayscale frame
            bbox: New bounding box (optional, uses current if not provided)
        """
        if bbox is not None:
            self.x, self.y, self.w, self.h = bbox
        
        self.points = self._find_points_in_box(frame_gray)
        self.prev_gray = frame_gray.copy()
        self.frames_since_update = 0
        self.confidence = 1.0
    
    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Return current bounding box."""
        return (self.x, self.y, self.w, self.h)
    
    def get_center(self) -> Tuple[int, int]:
        """Return center point."""
        return (self.x + self.w // 2, self.y + self.h // 2)
    
    def get_tracked_points(self) -> Optional[np.ndarray]:
        """Return current tracked points for visualization."""
        if self.points is None:
            return None
        return self.points.reshape(-1, 2)


class OptFlowTracker:
    """Multi-object optical flow tracker."""
    
    def __init__(self, max_corners: int = 20, quality_level: float = 0.3,
                 min_distance: int = 7, max_frames_lost: int = 10):
        """
        Args:
            max_corners: Maximum corners to track per object
            quality_level: Shi-Tomasi quality threshold
            min_distance: Minimum distance between corners
            max_frames_lost: Frames before removing lost track
        """
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.max_frames_lost = max_frames_lost
        
        self.tracks: List[OptFlowTrack] = []
        
        # Reset ID counter
        OptFlowTrack._id_counter = 0
    
    def create_tracks(self, frame_gray: np.ndarray, detections: List):
        """
        Create new tracks from detections.
        
        Args:
            frame_gray: Grayscale frame
            detections: List of Detection objects or dicts with x, y, w, h
        """
        self.tracks = []
        
        for det in detections:
            # Support both Detection objects and dicts
            if hasattr(det, 'x'):
                x, y, dw, dh = det.x, det.y, det.w, det.h
            else:
                x, y, dw, dh = det['x'], det['y'], det['w'], det['h']
            
            track = OptFlowTrack(
                frame_gray, 
                (int(x), int(y), int(dw), int(dh)),
                self.max_corners,
                self.quality_level,
                self.min_distance
            )
            
            if track.points is not None:
                self.tracks.append(track)
    
    @profile
    def update(self, frame_gray: np.ndarray) -> List[OptFlowTrack]:
        """
        Update all tracks with new frame.
        
        Args:
            frame_gray: Grayscale frame
            
        Returns:
            List of active (non-lost) tracks
        """
        active_tracks = []
        
        for track in self.tracks:
            found = track.update(frame_gray)
            
            if found:
                active_tracks.append(track)
            elif track.frames_since_update < self.max_frames_lost:
                # Keep track but mark as uncertain
                active_tracks.append(track)
            else:
                track.lost = True
        
        self.tracks = [t for t in self.tracks if not t.lost]
        return self.tracks
    
    def reinitialize_tracks(self, frame_gray: np.ndarray, detections: List):
        """
        Reinitialize existing tracks with new detections (e.g., when YOLO runs).
        
        Matches new detections to existing tracks by center distance.
        """
        if not self.tracks or not detections:
            self.create_tracks(frame_gray, detections)
            return
        
        # Match detections to tracks by center distance
        for det in detections:
            if hasattr(det, 'x'):
                x, y, dw, dh = det.x, det.y, det.w, det.h
            else:
                x, y, dw, dh = det['x'], det['y'], det['w'], det['h']
            
            det_center = (x + dw // 2, y + dh // 2)
            
            # Find closest track
            best_track = None
            best_dist = float('inf')
            
            for track in self.tracks:
                track_center = track.get_center()
                dist = np.sqrt((det_center[0] - track_center[0])**2 + 
                              (det_center[1] - track_center[1])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_track = track
            
            # If close enough, reinitialize that track
            if best_track is not None and best_dist < max(dw, dh) * 2:
                best_track.reinitialize(frame_gray, (int(x), int(y), int(dw), int(dh)))
    
    def get_active_tracks(self) -> List[OptFlowTrack]:
        """Return all active tracks."""
        return [t for t in self.tracks if not t.lost]


def draw_optflow_tracks(frame: np.ndarray, tracks: List[OptFlowTrack], 
                        draw_points: bool = True, draw_trail: bool = True,
                        color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Draw optical flow tracks on frame.
    
    Args:
        frame: BGR frame to draw on
        tracks: List of OptFlowTrack objects
        draw_points: Whether to draw individual tracked points
        draw_trail: Whether to draw movement trail
        color: BGR color for drawing
        
    Returns:
        Frame with tracks drawn
    """
    display = frame.copy()
    
    for track in tracks:
        x, y, w, h = track.get_bbox()
        
        # Draw bounding box
        cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
        
        # Draw tracked points
        if draw_points:
            points = track.get_tracked_points()
            if points is not None:
                for pt in points:
                    cv2.circle(display, (int(pt[0]), int(pt[1])), 3, (0, 0, 255), -1)
        
        # Draw trail
        if draw_trail and len(track.trail) > 1:
            for j in range(1, len(track.trail)):
                cv2.line(display, track.trail[j-1], track.trail[j], (255, 0, 255), 2)
        
        # Draw center
        cx, cy = track.get_center()
        cv2.circle(display, (cx, cy), 5, color, -1)
        
        # Draw info
        info = f"ID:{track.track_id} pts:{len(track.points) if track.points is not None else 0}"
        cv2.putText(display, info, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return display

