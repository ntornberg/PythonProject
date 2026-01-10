"""
Template matching tracker for high-contrast targets.

Works by:
1. Extracting a template from the initial YOLO detection
2. Searching for that template in subsequent frames (within a search window)
3. Using normalized cross-correlation for robust matching

Ideal for distinctive patterns like iron cross targets.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional

# Line profiler decorator (no-op if not profiling)
import builtins
profile = getattr(builtins, "profile", lambda f: f)


class TemplateTrack:
    """Single tracked object using template matching."""
    
    _id_counter = 0
    
    def __init__(self, template: np.ndarray, bbox: Tuple[int, int, int, int], 
                 search_margin: int = 100):
        """
        Args:
            template: Grayscale template image
            bbox: (x, y, w, h) bounding box
            search_margin: Pixels to expand search region beyond last known position
        """
        TemplateTrack._id_counter += 1
        self.track_id = TemplateTrack._id_counter
        
        self.template = template
        self.x, self.y, self.w, self.h = bbox
        self.search_margin = search_margin
        
        self.trail = [(self.x + self.w // 2, self.y + self.h // 2)]
        self.confidence = 1.0
        self.frames_since_update = 0
        self.lost = False
    
    @profile
    def update(self, frame_gray: np.ndarray, min_confidence: float = 0.5) -> bool:
        """
        Search for template in frame and update position.
        
        Args:
            frame_gray: Grayscale frame
            min_confidence: Minimum correlation to consider a match
            
        Returns:
            True if template was found, False otherwise
        """
        h, w = frame_gray.shape[:2]
        th, tw = self.template.shape[:2]
        
        # Define search region (expanded around last known position)
        x1 = max(0, self.x - self.search_margin)
        y1 = max(0, self.y - self.search_margin)
        x2 = min(w, self.x + self.w + self.search_margin)
        y2 = min(h, self.y + self.h + self.search_margin)
        
        # Ensure search region is larger than template
        if (x2 - x1) < tw or (y2 - y1) < th:
            self.frames_since_update += 1
            return False
        
        # Extract search region
        search_region = frame_gray[y1:y2, x1:x2]
        
        # Template matching
        result = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        self.confidence = max_val
        
        if max_val >= min_confidence:
            # Update position (convert from search region coords to frame coords)
            self.x = x1 + max_loc[0]
            self.y = y1 + max_loc[1]
            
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
            return False
    
    def update_template(self, frame_gray: np.ndarray):
        """Update template from current position (helps with slight appearance changes)."""
        h, w = frame_gray.shape[:2]
        
        # Ensure we're within bounds
        x1 = max(0, self.x)
        y1 = max(0, self.y)
        x2 = min(w, self.x + self.w)
        y2 = min(h, self.y + self.h)
        
        if x2 > x1 and y2 > y1:
            new_template = frame_gray[y1:y2, x1:x2].copy()
            # Blend with old template (70% old, 30% new) for stability
            if new_template.shape == self.template.shape:
                self.template = cv2.addWeighted(self.template, 0.7, new_template, 0.3, 0)
    
    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Return current bounding box."""
        return (self.x, self.y, self.w, self.h)
    
    def get_center(self) -> Tuple[int, int]:
        """Return center point."""
        return (self.x + self.w // 2, self.y + self.h // 2)


class TemplateTracker:
    """Multi-object template matching tracker."""
    
    def __init__(self, search_margin: int = 100, min_confidence: float = 0.5,
                 max_frames_lost: int = 10):
        """
        Args:
            search_margin: Pixels to expand search window
            min_confidence: Minimum correlation for match
            max_frames_lost: Frames before removing lost track
        """
        self.search_margin = search_margin
        self.min_confidence = min_confidence
        self.max_frames_lost = max_frames_lost
        
        self.tracks: List[TemplateTrack] = []
        
        # Reset ID counter
        TemplateTrack._id_counter = 0
    
    def create_tracks(self, frame_gray: np.ndarray, detections: List):
        """
        Create new tracks from YOLO detections.
        
        Args:
            frame_gray: Grayscale frame
            detections: List of Detection objects or dicts with x, y, w, h
        """
        self.tracks = []
        h, w = frame_gray.shape[:2]
        
        for det in detections:
            # Support both Detection objects and dicts
            if hasattr(det, 'x'):
                x, y, dw, dh = det.x, det.y, det.w, det.h
            else:
                x, y, dw, dh = det['x'], det['y'], det['w'], det['h']
            
            # Ensure within bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + dw)
            y2 = min(h, y + dh)
            
            if x2 > x1 and y2 > y1:
                template = frame_gray[y1:y2, x1:x2].copy()
                track = TemplateTrack(template, (x, y, dw, dh), self.search_margin)
                self.tracks.append(track)
    
    @profile
    def update(self, frame_gray: np.ndarray) -> List[TemplateTrack]:
        """
        Update all tracks with new frame.
        
        Args:
            frame_gray: Grayscale frame
            
        Returns:
            List of active (non-lost) tracks
        """
        active_tracks = []
        
        for track in self.tracks:
            found = track.update(frame_gray, self.min_confidence)
            
            if found:
                # Optionally update template periodically
                #if len(track.trail) % 10 == 0:
                    #track.update_template(frame_gray)
                active_tracks.append(track)
            elif track.frames_since_update < self.max_frames_lost:
                # Keep track but mark as uncertain
                active_tracks.append(track)
            else:
                track.lost = True
        
        self.tracks = [t for t in self.tracks if not t.lost]
        return self.tracks
    
    def get_active_tracks(self) -> List[TemplateTrack]:
        """Return all active tracks."""
        return [t for t in self.tracks if not t.lost]
