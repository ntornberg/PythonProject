"""
Telemetry loading utilities.
Handles GPS frame extraction from telemetry JSON files.
"""

import json
from pathlib import Path


def load_valid_gps_frames(telemetry_path: str | Path) -> set[int]:
    """Load telemetry and return a set of frame numbers that have GPS data.
    
    Only these exact frame numbers should be processed for detection.
    
    Args:
        telemetry_path: Path to telemetry JSON file
        
    Returns:
        Set of frame numbers with valid GPS coordinates
    """
    with open(telemetry_path, 'r') as f:
        telemetry = json.load(f)['computed_telemetry']

    # Build set of exact frame numbers from telemetry (these are the GPS frames)
    valid_frames = set()
    for entry in telemetry:
        lat = entry.get('latitude')
        lon = entry.get('longitude')
        # heading = entry.get('heading')  # Available but not used for filtering
        if lat and lon and lat != 0 and lon != 0:
            valid_frames.add(entry['frame_number'])

    return valid_frames


def load_telemetry(telemetry_path: str | Path) -> list[dict]:
    """Load full telemetry data.
    
    Args:
        telemetry_path: Path to telemetry JSON file
        
    Returns:
        List of telemetry entries with frame_number, latitude, longitude, heading, etc.
    """
    with open(telemetry_path, 'r') as f:
        return json.load(f)['computed_telemetry']


def get_telemetry_for_frame(telemetry: list[dict], frame_number: int) -> dict | None:
    """Find the closest telemetry entry for a given frame number.
    
    Args:
        telemetry: List of telemetry entries
        frame_number: Target frame number
        
    Returns:
        Closest telemetry entry or None if empty
    """
    if not telemetry:
        return None
    return min(telemetry, key=lambda t: abs(t['frame_number'] - frame_number))
