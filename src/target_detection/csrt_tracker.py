"""
CSRT (Channel and Spatial Reliability Tracker) multi-object tracker.

Uses OpenCV's CSRT tracker for each target, providing better robustness
against scale and rotation changes compared to template matching.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional

# Line profiler decorator (no-op if not profiling)
import builtins
profile = getattr(builtins, "profile", lambda f: f)


def create_tracker():
    """Create best available OpenCV tracker (CSRT preferred, KCF fallback)."""
    # Try CSRT first (best quality, requires opencv-contrib)
    if hasattr(cv2, 'TrackerCSRT_create'):
        return cv2.TrackerCSRT_create(), "CSRT"
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'):
        return cv2.legacy.TrackerCSRT_create(), "CSRT"
    
    # Fall back to KCF (available in base opencv-python)
    if hasattr(cv2, 'TrackerKCF_create'):
        return cv2.TrackerKCF_create(), "KCF"
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'):
        return cv2.legacy.TrackerKCF_create(), "KCF"
    
    # Last resort: MOSSE (fastest but least accurate)
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerMOSSE_create'):
        return cv2.legacy.TrackerMOSSE_create(), "MOSSE"
    
    raise RuntimeError("No suitable OpenCV tracker available. Install opencv-contrib-python.")


class CSRTTrack:
    """Single tracked object using OpenCV CSRT (or fallback tracker)."""
    
    _id_counter = 0
    _tracker_type = None  # Will be set on first creation
    
    def __init__(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
        """
        Args:
            frame: BGR or grayscale frame to initialize tracker
            bbox: (x, y, w, h) bounding box
        """
        CSRTTrack._id_counter += 1
        self.track_id = CSRTTrack._id_counter
        
        self.x, self.y, self.w, self.h = bbox
        
        # Create tracker using best available method
        self.tracker, tracker_type = create_tracker()
        if CSRTTrack._tracker_type is None:
            CSRTTrack._tracker_type = tracker_type
            print(f"[Tracker] Using {tracker_type} tracker")
        
        # Initialize with bbox (CSRT expects x, y, w, h as tuple)
        success = self.tracker.init(frame, (self.x, self.y, self.w, self.h))
        self.initialized = success
        
        self.trail = [(self.x + self.w // 2, self.y + self.h // 2)]
        self.confidence = 1.0 if success else 0.0
        self.frames_since_update = 0
        self.lost = not success
    
    @profile
    def update(self, frame: np.ndarray, min_confidence: float = 0.5) -> bool:
        """
        Update tracker with new frame.
        
        Args:
            frame: BGR or grayscale frame
            min_confidence: Minimum confidence to consider a match (unused for CSRT, kept for API compat)
            
        Returns:
            True if target was tracked, False otherwise
        """
        if self.lost or not self.initialized:
            return False
        
        h, w = frame.shape[:2]
        
        # Update tracker
        success, bbox = self.tracker.update(frame)
        
        if success:
            self.x, self.y, self.w, self.h = [int(v) for v in bbox]
            self.confidence = 1.0  # CSRT doesn't provide confidence, assume 1.0 if successful
            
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
            
            self.frames_since_update = 0
            return True
        else:
            self.frames_since_update += 1
            self.confidence = 0.0
            return False
    
    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Return current bounding box."""
        return (self.x, self.y, self.w, self.h)
    
    def get_center(self) -> Tuple[int, int]:
        """Return center point."""
        return (self.x + self.w // 2, self.y + self.h // 2)


class CSRTTracker:
    """Multi-object CSRT tracker."""
    
    def __init__(self, search_margin: int = 100, min_confidence: float = 0.5,
                 max_frames_lost: int = 10):
        """
        Args:
            search_margin: Unused, kept for API compatibility with TemplateTracker
            min_confidence: Unused, kept for API compatibility
            max_frames_lost: Frames before removing lost track
        """
        self.search_margin = search_margin  # Unused but kept for API compat
        self.min_confidence = min_confidence  # Unused but kept for API compat
        self.max_frames_lost = max_frames_lost
        
        self.tracks: List[CSRTTrack] = []
        
        # Reset ID counter
        CSRTTrack._id_counter = 0
    
    def create_tracks(self, frame: np.ndarray, detections: List[Dict]):
        """
        Create new tracks from YOLO detections.
        
        Args:
            frame: BGR or grayscale frame (CSRT works with both)
            detections: List of detection dicts with x, y, w, h
        """
        self.tracks = []
        h, w = frame.shape[:2]
        
        for det in detections:
            x, y, dw, dh = det['x'], det['y'], det['w'], det['h']
            
            # Ensure within bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + dw)
            y2 = min(h, y + dh)
            
            if x2 > x1 and y2 > y1:
                track = CSRTTrack(frame, (x1, y1, x2 - x1, y2 - y1))
                if track.initialized:
                    self.tracks.append(track)
    
    @profile
    def update(self, frame: np.ndarray) -> List[CSRTTrack]:
        """
        Update all tracks with new frame.
        
        Args:
            frame: BGR or grayscale frame
            
        Returns:
            List of active (non-lost) tracks
        """
        active_tracks = []
        
        for track in self.tracks:
            found = track.update(frame, self.min_confidence)
            
            if found:
                active_tracks.append(track)
            elif track.frames_since_update < self.max_frames_lost:
                # Keep track but mark as uncertain
                active_tracks.append(track)
            else:
                track.lost = True
        
        self.tracks = [t for t in self.tracks if not t.lost]
        return self.tracks
    
    def get_active_tracks(self) -> List[CSRTTrack]:
        """Return all active tracks."""
        return [t for t in self.tracks if not t.lost]
