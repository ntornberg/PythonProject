"""
First pass detection - YOLO-only scan of video frames.

Uses streaming mode with PyAV for efficient sequential decoding.
Only uses YOLO slicing detection, no classical geometry detection.
"""

import builtins
import json
import threading
import time
from queue import Queue
from typing import Any, Dict, List, Optional

import av
import cv2
import numpy as np

from .config import (
    DETECTION_CROPS_DIR,
    DETECTIONS_PATH,
    FIRST_PASS_FRAME_SKIP,
    FIRST_PASS_START_TIME,
    PREVIEW_MODE,
    SAVE_DETECTION_CROPS,
    TELEMETRY_PATH,
    VIDEO_PATH,
)
from .detection import Detection, FrameDetections
from .telemetry import load_valid_gps_frames
from .template_tracker import TemplateTracker
from .utils.video import get_video_info
from .visualization import draw_first_pass_overlay, reset_redraw, show_image
from .yolo_detector import (
    draw_yolo_detections,
    is_yolo_available,
    load_yolo_model,
    run_sliced_inference,
)

profile = getattr(builtins, "profile", lambda f: f)


class FirstPassDetector:
    """YOLO-based first pass detector with optical flow tracking."""
    
    def __init__(
        self, 
        video_path: Optional[str] = None,
        telemetry_path: Optional[str] = None,
        output_path: Optional[str] = None,
        preview_mode: bool = PREVIEW_MODE,
        frame_skip: int = FIRST_PASS_FRAME_SKIP,
        start_time: float = FIRST_PASS_START_TIME
    ):
        """Initialize the first pass detector.
        
        Args:
            video_path: Path to video file
            telemetry_path: Path to telemetry JSON
            output_path: Path to save detections
            preview_mode: Whether to show preview windows
            frame_skip: Process every Nth GPS frame
            start_time: Start time in seconds
        """
        self.video_path = video_path or str(VIDEO_PATH)
        self.telemetry_path = telemetry_path or str(TELEMETRY_PATH)
        self.output_path = output_path or str(DETECTIONS_PATH)
        self.preview_mode = preview_mode
        self.frame_skip = frame_skip
        self.start_time = start_time
        
        # Template tracker - better for high-contrast targets at low resolution
        self.tracker = TemplateTracker(
            search_margin=200,  # Larger search window for fast motion
            min_confidence=0.7,  # Lower threshold - targets are distinctive
            max_frames_lost=4   # Keep tracks longer before giving up
        )
        self.state = "SEARCH"
        self.search_frame = 0
        
        # Will be populated during run
        self.yolo_model = None
        self.video_info = None
        self.gps_frames_to_process = []
        self.all_detections = []
        
    def _load_gps_frames(self) -> List[int]:
        """Load and filter GPS frames from telemetry."""
        valid_gps_frames = load_valid_gps_frames(self.telemetry_path)
        gps_frames_sorted = sorted(valid_gps_frames)
        print(f"Loaded {len(gps_frames_sorted)} GPS frames from telemetry")
        
        # Get video info
        self.video_info = get_video_info(self.video_path)
        fps = self.video_info['fps']
        if fps == 0:
            fps = 30
        
        # Calculate start frame
        start_frame = int(self.start_time * fps)
        
        # Build list of GPS frames to process
        gps_frames_after_start = [f for f in gps_frames_sorted if f >= start_frame]
        gps_frames_to_process = gps_frames_after_start[::self.frame_skip]
        
        print(f"GPS frames after start time: {len(gps_frames_after_start)}")
        print(f"GPS frames to process (with skip={self.frame_skip}): {len(gps_frames_to_process)}")
        print(f"Video: {self.video_info['width']}x{self.video_info['height']}")
        
        return gps_frames_to_process
    
    @profile
    def _load_yolo_model(self) -> bool:
        """Load YOLO model for detection.
        
        Returns:
            True if model loaded successfully, False otherwise
        """
        if not is_yolo_available():
            print("ERROR: YOLO detection not available. Cannot run first pass.")
            return False
        
        self.yolo_model = load_yolo_model()
        if not self.yolo_model:
            print("ERROR: YOLO model failed to load. Cannot run first pass.")
            return False
        
        print("YOLO slicing detection ENABLED")
        return True
    
    @profile
    def _process_frame(self, frame, current_idx: int) -> tuple[list[Any], list[dict]]:
        """Process a single frame with YOLO OBB detection.
        
        Args:
            frame: BGR frame from video
            current_idx: Frame index
            
        Returns:
            List of detection dictionaries
        """
        _ = current_idx
        yolo_detections = run_sliced_inference(frame, model=self.yolo_model, verbose=False)
        
        # Convert YOLO OBB detections to Detection objects
        frame_detections = [Detection.from_yolo(yolo_det) for yolo_det in yolo_detections]
        
        return frame_detections, yolo_detections
    
    def _save_crops(self, frame: np.ndarray, detections: List[Detection],
                    frame_id: int, padding: int = 20, is_yolo: bool = False):
        """Save cropped regions of tracked detections for review.
        
        Args:
            frame: Source image (BGR, at processing resolution)
            detections: List of Detection objects
            frame_id: Frame number for filename
            padding: Pixels to add around each detection
            is_yolo: Whether these are YOLO detections (affects filename)
        """
        from pathlib import Path
        
        output_path = Path(DETECTION_CROPS_DIR)
        output_path.mkdir(parents=True, exist_ok=True)
        
        h, w = frame.shape[:2]
        
        for i, det in enumerate(detections):
            x1, y1 = det.x, det.y
            x2, y2 = x1 + det.w, y1 + det.h
            
            # Add padding (clamped to image bounds)
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            
            crop = frame[y1:y2, x1:x2]
            
            track_id = det.track_id if det.track_id is not None else i
            conf = det.confidence
            if is_yolo:
                filename = f"det_frame{frame_id:06d}_id{track_id}_yolo_conf{conf:.2f}.jpg"
            else:
                filename = f"track_frame{frame_id:06d}_id{track_id}_conf{conf:.2f}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), crop)
    
    @profile
    def _visualize(self, frame, current_idx: int, frames_decoded: int, 
                    tracked_detections: List[Detection], yolo_detections: List[Dict]) -> bool:
        """Show preview visualization.
        
        Args:
            frame: BGR frame
            current_idx: Current frame index
            frames_decoded: Total frames decoded
            tracked_detections: Confirmed tracked detections
            yolo_detections: Raw YOLO detections for drawing
            
        Returns:
            True to quit, False to continue
        """
        display = frame.copy()
        
        # Draw raw YOLO detections in yellow (background)
        if yolo_detections:
            display = draw_yolo_detections(display, yolo_detections)
        
        # Draw template-tracked targets in green
        for det in tracked_detections:
            x, y, w, h = det.x, det.y, det.w, det.h
            track_id = det.track_id or 0
            confidence = det.confidence
            
            # Color based on confidence (green = high, yellow = low)
            if confidence >= 0.6:
                color = (0, 255, 0)  # Green
            elif confidence >= 0.4:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 165, 255)  # Orange
            
            # Draw box
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
            
            # Draw track ID and confidence
            label = f"ID:{track_id} ({confidence:.2f})"
            cv2.putText(display, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw center point
            cx, cy = x + w//2, y + h//2
            cv2.circle(display, (cx, cy), 5, color, -1)
        
        # Add state indicator
        num_tracks = len(tracked_detections)
        state_text = f"Template Tracking: {num_tracks} targets | State: {self.state}"
        cv2.putText(display, state_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw overlay
        draw_first_pass_overlay(display, current_idx, frames_decoded, 0, num_tracks)
        
        show_image('Detection Feed', display)
        reset_redraw()

        key = cv2.waitKey(1) & 0xFF
        
        # Handle pause
        if key == ord('p'):
            print("\nPaused. Press 'p' to resume, 'q' to quit.")
            while True:
                pause_key = cv2.waitKey(30) & 0xFF
                if pause_key == ord('p'):
                    print("Resuming...")
                    return False  # Continue
                elif pause_key == ord('q'):
                    return True  # Quit
                # Allow zoom/pan while paused
                from .visualization import check_redraw
                if check_redraw():
                    show_image('Detection Feed', display)
                    reset_redraw()
        
        return key == ord('q')
    
    @profile
    def run(self) -> List[Dict]:
        """Run first pass detection on video.
        
        Returns:
            List of detection dictionaries, one per frame with detections
        """
        start_time = time.time()
        self.all_detections = []
        
        # Load GPS frames
        self.gps_frames_to_process = self._load_gps_frames()
        if not self.gps_frames_to_process:
            print("No GPS frames to process")
            return self.all_detections
        
        # Print mode
        mode_str = "YOLO-only" if not self.preview_mode else "YOLO-only + Preview"
        print(f"=== FIRST PASS ({mode_str}) ===")
        print(f"Decoding all frames sequentially, saving only GPS frames (every {self.frame_skip}th)")
        
        # Load YOLO model
        if not self._load_yolo_model():
            return self.all_detections
        
        # Convert GPS frames to set for O(1) lookup
        gps_frames_set = set(self.gps_frames_to_process)
        
        # Open video for streaming
        container = av.open(self.video_path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 0
        
        fps = self.video_info['fps']
        
        # Seek to start frame
        start_frame = int(self.start_time * fps)
        if start_frame > 0:
            target_timestamp = int(start_frame / fps / stream.time_base)
            container.seek(target_timestamp, stream=stream, backward=True, any_frame=False)
            print(f"Seeked to start frame ~{start_frame}")
        
        frames_decoded = 0
        frames_with_gps = 0
        max_frame = max(self.gps_frames_to_process)
        
        # Processing scale - decode at reduced resolution for speed
        scale_factor = 0.24097
        proc_w = int(self.video_info['width'] * scale_factor)
        proc_h = int(self.video_info['height'] * scale_factor)
        print(
            f"\nDecoding at {proc_w}x{proc_h} (0.25x) for speed, "
            f"saving {len(self.gps_frames_to_process)} GPS frames..."
        )
        
        # Async decode buffer
        frame_queue = Queue(maxsize=60)  # Buffer 30 frames
        decode_done = threading.Event()
        
        @profile
        def decode_worker():
            """Background thread: Decode ONLY to BGR (fastest path)."""
            try:
                for decoded_frame in container.decode(video=0):
                    frame_idx = int(decoded_frame.pts * stream.time_base * fps)
                    if frame_idx > max_frame:
                        break
                    # OPTIMIZATION: Decode ONCE to BGR only.
                    # Skip gray8 reformat entirely (saves ~32s).
                    # Convert to gray in main loop with cv2 (much faster).
                    bgr = decoded_frame.reformat(
                        width=proc_w, 
                        height=proc_h, 
                        format='bgr24'
                    ).to_ndarray()
                    frame_queue.put((frame_idx, bgr))
            finally:
                decode_done.set()
                frame_queue.put(None)  # Sentinel to signal end
        
        # Start decoder thread
        decoder = threading.Thread(target=decode_worker, daemon=True)
        decoder.start()
        
        # Main processing loop - consume from queue
        while True:
            item = frame_queue.get()
            if item is None:
                break
                
            current_idx, frame = item
            # Convert to grayscale with OpenCV (instant, SIMD-optimized)
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames_decoded += 1
            
            frame_detections = []
            yolo_detections = []
            tracked_detections = []
            
            if self.state == "SEARCH":
                # Run YOLO to find targets
                if frames_decoded == 1 or current_idx - self.search_frame >= 60:
                    frame_detections, yolo_detections = self._process_frame(frame, current_idx)
                    self.search_frame = current_idx
                    
                    if frame_detections:
                        # Save detection crops for review
                        if SAVE_DETECTION_CROPS:
                            self._save_crops(
                                frame, frame_detections,
                                frame_id=current_idx,
                                is_yolo=True
                            )
                        
                        # Create templates from YOLO detections
                        self.tracker.create_tracks(frame_gray, frame_detections)
                        self.state = "TRACKING"
                        print(f"\n[YOLO] Frame {current_idx}: Found {len(frame_detections)} targets, created templates")
                        
            elif self.state == "TRACKING":
                # Update templates using template matching
                active_tracks = self.tracker.update(frame_gray)
                
                # Force re-search every 60 frames to correct drift
                if current_idx - self.search_frame >= 60:
                    self.state = "SEARCH"
                    print(f"\n[TRACK] Frame {current_idx}: Forcing re-search")
                elif not active_tracks:
                    self.state = "SEARCH"
                    print(f"\n[TRACK] Frame {current_idx}: Lost all tracks, switching to SEARCH")
            
            # Build tracked detections from active tracks (at processing resolution)
            for track in self.tracker.get_active_tracks():
                tracked_detections.append(Detection.from_track(track, state=self.state))

            # Use tracked detections for output
            frame_detections = tracked_detections

            if SAVE_DETECTION_CROPS and frame_detections:
                self._save_crops(
                    frame, frame_detections,
                    frame_id=current_idx
                )
            
            # Only save detections for GPS frames (scale up to original resolution)
            is_gps_frame = current_idx in gps_frames_set
            if is_gps_frame and frame_detections:
                # Scale coordinates back to original resolution using Detection.scale()
                scaled_detections = [det.scale(scale_factor) for det in frame_detections]
                
                # Save template tracker crops for review (using processing-resolution frame)
                if SAVE_DETECTION_CROPS and tracked_detections:
                    self._save_crops(frame, tracked_detections, current_idx)
                
                # Store using FrameDetections for consistent serialization
                frame_dets = FrameDetections(frame_number=current_idx, detections=scaled_detections)
                self.all_detections.append(frame_dets)
                frames_with_gps += 1
            
            # Progress indicator
            if frames_decoded % 50 == 0 or is_gps_frame:
                num_tracks = len(self.tracker.get_active_tracks())
                print(
                    f"\rDecoded {frames_decoded} frames, saved {frames_with_gps} GPS, "
                    f"tracking {num_tracks} targets...",
                    end="",
                    flush=True,
                )
            
            # Preview mode
            if self.preview_mode:
                if self._visualize(frame, current_idx, frames_decoded, tracked_detections, yolo_detections):
                    break
        
        container.close()
        
        # Print summary
        elapsed = time.time() - start_time
        print("\n\nFirst pass complete:")
        print(f"  Total time: {elapsed:.1f}s")
        print(f"  Frames decoded: {frames_decoded}")
        print(f"  GPS frames saved: {frames_with_gps}")
        print(f"  Frames with detections: {len(self.all_detections)}")
        if frames_decoded > 0:
            print(f"  Avg time per frame: {elapsed/frames_decoded:.4f}s")
        
        # Save detections
        self.save_detections()
        
        if self.preview_mode:
            cv2.destroyAllWindows()
        
        return self.all_detections
    
    def save_detections(self, output_path: Optional[str] = None):
        """Save detections to JSON file.
        
        Args:
            output_path: Optional custom output path
        """
        path = output_path or self.output_path
        
        # Convert FrameDetections objects to dicts for JSON serialization
        detections_list = [
            fd.to_dict() if isinstance(fd, FrameDetections) else fd 
            for fd in self.all_detections
        ]
        
        with open(path, 'w') as f:
            json.dump({
                "total_frames_with_detections": len(self.all_detections),
                "detections": detections_list
            }, f, indent=2)
        print(f"Saved detections to {path}")


def run_first_pass(video_path=None, telemetry_path=None, output_path=None):
    """Run first pass detection (functional interface for backward compatibility).
    
    Args:
        video_path: Path to video file
        telemetry_path: Path to telemetry JSON
        output_path: Path to save detections
        
    Returns:
        List of detection dictionaries
    """
    detector = FirstPassDetector(
        video_path=video_path,
        telemetry_path=telemetry_path,
        output_path=output_path
    )
    return detector.run()
