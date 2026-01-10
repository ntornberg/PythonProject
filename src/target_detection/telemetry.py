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


