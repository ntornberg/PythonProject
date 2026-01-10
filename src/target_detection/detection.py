"""
Unified detection data classes for target detection pipeline.

Provides structured, type-safe representations of detections from various sources
(YOLO, template matching, classical CV) with consistent interfaces.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Tuple
from enum import Enum


class DetectionMethod(Enum):
    """Source/method used to generate the detection."""
    YOLO_OBB = "yolo_obb"
    TEMPLATE_MATCH = "template_match"
    CLASSICAL_CV = "classical_cv"
    MANUAL = "manual"


@dataclass
class Keypoint:
    """A single keypoint with coordinates and visibility."""
    x: float
    y: float
    visibility: float = 1.0
    
    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "visibility": self.visibility}
    
    @classmethod
    def from_dict(cls, data: dict) -> "Keypoint":
        return cls(
            x=data["x"],
            y=data["y"],
            visibility=data.get("visibility", 1.0)
        )


@dataclass
class OrientedBoundingBox:
    """Oriented bounding box with rotation."""
    cx: float  # Center x
    cy: float  # Center y
    w: float   # Width
    h: float   # Height
    angle: float  # Rotation angle in radians
    corners: List[Tuple[float, float]] = field(default_factory=list)  # 4 corner points
    
    def to_dict(self) -> dict:
        return {
            "cx": self.cx,
            "cy": self.cy,
            "w": self.w,
            "h": self.h,
            "angle": self.angle,
            "corners": self.corners
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "OrientedBoundingBox":
        return cls(
            cx=data["cx"],
            cy=data["cy"],
            w=data["w"],
            h=data["h"],
            angle=data["angle"],
            corners=data.get("corners", [])
        )
    
    def get_center(self) -> Tuple[float, float]:
        """Return center point."""
        return (self.cx, self.cy)
    
    def scale(self, factor: float) -> "OrientedBoundingBox":
        """Return a new OBB scaled by the given factor."""
        return OrientedBoundingBox(
            cx=self.cx / factor,
            cy=self.cy / factor,
            w=self.w / factor,
            h=self.h / factor,
            angle=self.angle,
            corners=[(c[0] / factor, c[1] / factor) for c in self.corners]
        )


@dataclass
class Detection:
    """
    Unified detection data structure.
    
    Represents a single detected target with bounding box, confidence,
    and optional metadata from various detection methods.
    """
    # Core bounding box (axis-aligned)
    x: int
    y: int
    w: int
    h: int
    
    # Detection metadata
    confidence: float = 1.0
    method: DetectionMethod = DetectionMethod.YOLO_OBB
    
    # Optional tracking info
    track_id: Optional[int] = None
    state: Optional[str] = None
    
    # Optional keypoint (target center point)
    keypoint: Optional[Keypoint] = None
    
    # Optional oriented bounding box
    obb: Optional[OrientedBoundingBox] = None
    
    # Classical CV metrics (optional)
    vertices: int = 4
    circularity: Optional[float] = None
    extent: Optional[float] = None
    solidity: Optional[float] = None
    
    @property
    def area(self) -> int:
        """Compute area from width and height."""
        return self.w * self.h
    
    @property
    def center(self) -> Tuple[float, float]:
        """Return center point of the bounding box."""
        return (self.x + self.w / 2, self.y + self.h / 2)
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return (x, y, w, h) tuple."""
        return (self.x, self.y, self.w, self.h)
    
    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) format."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "area": self.area,
            "confidence": self.confidence,
            "detection_method": self.method.value,
            "vertices": self.vertices,
        }
        
        if self.track_id is not None:
            result["track_id"] = self.track_id
        if self.state is not None:
            result["state"] = self.state
        if self.keypoint is not None:
            result["yolo_keypoint"] = self.keypoint.to_dict()
        if self.obb is not None:
            result["obb"] = self.obb.to_dict()
        if self.circularity is not None:
            result["circularity"] = self.circularity
        if self.extent is not None:
            result["extent"] = self.extent
        if self.solidity is not None:
            result["solidity"] = self.solidity
            
        return result
    
    @classmethod
    def from_dict(cls, data: dict) -> "Detection":
        """Create Detection from dictionary."""
        # Parse method
        method_str = data.get("detection_method", "yolo_obb")
        try:
            method = DetectionMethod(method_str)
        except ValueError:
            method = DetectionMethod.YOLO_OBB
        
        # Parse keypoint
        keypoint = None
        kp_data = data.get("yolo_keypoint")
        if kp_data:
            keypoint = Keypoint.from_dict(kp_data)
        
        # Parse OBB
        obb = None
        obb_data = data.get("obb")
        if obb_data:
            obb = OrientedBoundingBox.from_dict(obb_data)
        
        # Get confidence with proper fallback
        conf = data.get("confidence")
        if conf is None:
            conf = data.get("yolo_confidence")
        if conf is None:
            conf = 1.0
        
        return cls(
            x=data["x"],
            y=data["y"],
            w=data["w"],
            h=data["h"],
            confidence=float(conf),
            method=method,
            track_id=data.get("track_id"),
            state=data.get("state"),
            keypoint=keypoint,
            obb=obb,
            vertices=data.get("vertices", 4),
            circularity=data.get("circularity"),
            extent=data.get("extent"),
            solidity=data.get("solidity"),
        )
    
    @classmethod
    def from_yolo(cls, yolo_det: dict) -> "Detection":
        """Create Detection from raw YOLO detection output."""
        x1, y1, x2, y2 = yolo_det['bbox']
        w = int(x2 - x1)
        h = int(y2 - y1)
        
        # Parse OBB if present
        obb = None
        keypoint = None
        obb_data = yolo_det.get('obb')
        if obb_data:
            obb = OrientedBoundingBox(
                cx=obb_data['cx'],
                cy=obb_data['cy'],
                w=obb_data['w'],
                h=obb_data['h'],
                angle=obb_data['angle'],
                corners=obb_data.get('corners', [])
            )
            keypoint = Keypoint(x=obb_data['cx'], y=obb_data['cy'])
        
        return cls(
            x=int(x1),
            y=int(y1),
            w=w,
            h=h,
            confidence=yolo_det['confidence'],
            method=DetectionMethod.YOLO_OBB,
            keypoint=keypoint,
            obb=obb,
        )
    
    @classmethod
    def from_track(cls, track, state: str = "TRACKING") -> "Detection":
        """Create Detection from a TemplateTrack or CSRTTrack."""
        x, y, w, h = track.get_bbox()
        cx, cy = track.get_center()
        
        return cls(
            x=x,
            y=y,
            w=w,
            h=h,
            confidence=track.confidence,
            method=DetectionMethod.TEMPLATE_MATCH,
            track_id=track.track_id,
            state=state,
            keypoint=Keypoint(x=float(cx), y=float(cy)),
        )
    
    def scale(self, factor: float) -> "Detection":
        """Return a new Detection scaled by the given factor (for resolution changes)."""
        scaled_keypoint = None
        if self.keypoint:
            scaled_keypoint = Keypoint(
                x=self.keypoint.x / factor,
                y=self.keypoint.y / factor,
                visibility=self.keypoint.visibility
            )
        
        scaled_obb = None
        if self.obb:
            scaled_obb = self.obb.scale(factor)
        
        return Detection(
            x=int(self.x / factor),
            y=int(self.y / factor),
            w=int(self.w / factor),
            h=int(self.h / factor),
            confidence=self.confidence,
            method=self.method,
            track_id=self.track_id,
            state=self.state,
            keypoint=scaled_keypoint,
            obb=scaled_obb,
            vertices=self.vertices,
            circularity=self.circularity,
            extent=self.extent,
            solidity=self.solidity,
        )


@dataclass
class FrameDetections:
    """Container for all detections in a single frame."""
    frame_number: int
    detections: List[Detection] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "frame_number": self.frame_number,
            "detections": [d.to_dict() for d in self.detections]
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "FrameDetections":
        """Create FrameDetections from dictionary."""
        return cls(
            frame_number=data["frame_number"],
            detections=[Detection.from_dict(d) for d in data.get("detections", [])]
        )
    
    def scale(self, factor: float) -> "FrameDetections":
        """Return a new FrameDetections with all detections scaled."""
        return FrameDetections(
            frame_number=self.frame_number,
            detections=[d.scale(factor) for d in self.detections]
        )
