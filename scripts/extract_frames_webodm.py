"""
Extract video frames for WebODM processing.

Filters frames based on:
- Relative altitude BELOW threshold (max_alt - offset) to get lower altitude frames
- Bank angle less than ±20 degrees

Output: Folder of JPEG images with embedded EXIF GPS metadata for WebODM.
"""

import json
import math
import os
import sys
from pathlib import Path

import cv2


def _ensure_src_on_path() -> None:
    repo_root = Path(__file__).parent.parent
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _get_config_paths():
    _ensure_src_on_path()
    from src.target_detection.config import TELEMETRY_PATH, VIDEO_PATH

    return VIDEO_PATH, TELEMETRY_PATH


def _get_output_settings(telemetry_path):
    telemetry_path = str(telemetry_path)
    output_dir = Path(__file__).parent.parent / "output" / "webodm_frames"
    alt_offset = 11.0  # meters to subtract from normalized altitude
    min_adjusted_alt = 20.0  # minimum adjusted altitude to keep
    max_bank_angle = 20.0  # degrees
    return telemetry_path, output_dir, alt_offset, min_adjusted_alt, max_bank_angle


# batch_extract_frames imported lazily in extract_and_save_frames() to avoid av dependency for inject-only mode

# Try to import piexif for EXIF metadata
try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    HAS_PIEXIF = False
    print("Warning: piexif not installed. GPS metadata will not be embedded.")
    print("Install with: pip install piexif")


def compute_bank_angle(grav_x: float, grav_y: float, grav_z: float) -> float:
    """Compute bank (roll) angle from gravity vector in degrees.
    
    Bank angle is the rotation around the forward (X) axis.
    Positive = right wing down, negative = left wing down.
    
    Args:
        grav_x, grav_y, grav_z: Normalized gravity vector components
        
    Returns:
        Bank angle in degrees (-180 to 180)
    """
    _ = grav_x
    # Bank angle from gravity: atan2(grav_y, grav_z)
    # When level: grav_y ≈ 0, grav_z ≈ 1 → bank ≈ 0
    bank_rad = math.atan2(grav_y, grav_z)
    return math.degrees(bank_rad)


def load_telemetry(telemetry_path: str) -> list[dict]:
    """Load telemetry data from JSON file."""
    with open(telemetry_path, 'r') as f:
        data = json.load(f)
    return data['computed_telemetry']


def decimal_to_dms(decimal_degrees: float) -> tuple:
    """Convert decimal degrees to degrees, minutes, seconds format for EXIF.
    
    Returns:
        Tuple of ((deg, 1), (min, 1), (sec*10000, 10000))
    """
    decimal_degrees = abs(decimal_degrees)
    
    degrees = int(decimal_degrees)
    minutes_float = (decimal_degrees - degrees) * 60
    minutes = int(minutes_float)
    seconds = (minutes_float - minutes) * 60
    
    return (
        (degrees, 1),
        (minutes, 1),
        (int(seconds * 10000), 10000)
    )


def create_gps_exif(lat: float, lon: float, alt: float) -> bytes:
    """Create EXIF data with GPS coordinates.
    
    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        alt: Altitude in meters
        
    Returns:
        EXIF bytes to embed in JPEG
    """
    if not HAS_PIEXIF:
        return None
    
    # Convert coordinates to DMS
    lat_dms = decimal_to_dms(lat)
    lon_dms = decimal_to_dms(lon)
    
    # Determine hemisphere references
    lat_ref = 'N' if lat >= 0 else 'S'
    lon_ref = 'E' if lon >= 0 else 'W'
    
    # GPS IFD
    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: lat_ref,
        piexif.GPSIFD.GPSLatitude: lat_dms,
        piexif.GPSIFD.GPSLongitudeRef: lon_ref,
        piexif.GPSIFD.GPSLongitude: lon_dms,
        piexif.GPSIFD.GPSAltitudeRef: 0,  # Above sea level
        piexif.GPSIFD.GPSAltitude: (int(alt * 100), 100),  # Altitude as fraction
    }
    
    exif_dict = {"GPS": gps_ifd, "0th": {}, "Exif": {}, "1st": {}, "thumbnail": None}
    
    return piexif.dump(exif_dict)


def filter_frames(telemetry: list[dict], 
                  alt_offset: float = 11.0,
                  min_adjusted_alt: float = 20.0,
                  max_bank_angle: float = 20.0) -> list[dict]:
    """Filter frames based on normalized altitude and bank angle criteria.
    
    Altitude logic:
    1. Normalize: normalized_alt = alt - min_alt
    2. Apply offset: adjusted_alt = normalized_alt - alt_offset
    3. Filter: keep frames where adjusted_alt > min_adjusted_alt
    
    Args:
        telemetry: List of telemetry entries
        alt_offset: Offset to subtract from normalized altitude (default 11m)
        min_adjusted_alt: Minimum adjusted altitude to keep (default 20m)
        max_bank_angle: Maximum absolute bank angle in degrees (default 20)
        
    Returns:
        Filtered list of telemetry entries, sorted by timestamp
    """
    # Find min/max altitude
    altitudes = [t['altitude'] for t in telemetry if t.get('altitude')]
    if not altitudes:
        print("No altitude data found!")
        return []
    
    min_alt = min(altitudes)
    max_alt = max(altitudes)
    
    # Calculate normalized altitude range
    max_normalized = max_alt - min_alt
    
    print(f"Raw altitude range: {min_alt:.1f}m - {max_alt:.1f}m")
    print(f"Normalized range: 0m - {max_normalized:.1f}m")
    print(f"Offset applied: -{alt_offset}m")
    print(f"Adjusted range: {-alt_offset:.1f}m - {max_normalized - alt_offset:.1f}m")
    print(f"Keeping frames with adjusted altitude > {min_adjusted_alt}m")
    print(f"Bank angle limit: ±{max_bank_angle}°")
    
    filtered = []
    for entry in telemetry:
        alt = entry.get('altitude', 0)
        
        # Step 1: Normalize (subtract min)
        normalized_alt = alt - min_alt
        
        # Step 2: Apply offset
        adjusted_alt = normalized_alt - alt_offset
        
        # Step 3: Keep only frames above threshold
        if adjusted_alt <= min_adjusted_alt:
            continue
            
        # Check bank angle
        grav_x = entry.get('grav_x', 0)
        grav_y = entry.get('grav_y', 0)
        grav_z = entry.get('grav_z', 1)
        
        bank = compute_bank_angle(grav_x, grav_y, grav_z)
        if abs(bank) > max_bank_angle:
            continue
        
        # Store computed values
        entry['bank_angle'] = bank
        entry['normalized_alt'] = normalized_alt
        entry['adjusted_alt'] = adjusted_alt
        filtered.append(entry)
    
    # Sort by timestamp (chronological order)
    filtered.sort(key=lambda x: x.get('timestamp_ms', x['frame_number']))
    
    return filtered


def extract_and_save_frames(video_path: str, 
                            frame_entries: list[dict],
                            output_dir: str) -> int:
    """Extract frames and save as JPEGs with sequential naming and GPS EXIF.
    
    Args:
        video_path: Path to video file
        frame_entries: List of telemetry entries with frame_number (sorted chronologically)
        output_dir: Directory to save frames
        
    Returns:
        Number of frames saved
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Lazy import to avoid av dependency for inject-only mode
    from src.target_detection.utils.video import batch_extract_frames
    
    # Get frame numbers
    frame_numbers = [e['frame_number'] for e in frame_entries]
    
    print(f"\nExtracting {len(frame_numbers)} frames...")
    frames_dict, (width, height) = batch_extract_frames(video_path, frame_numbers)
    
    saved = 0
    # Process in chronological order (frame_entries is already sorted)
    for seq_num, entry in enumerate(frame_entries, start=1):
        frame_num = entry['frame_number']
        frame = frames_dict.get(frame_num)
        if frame is None:
            continue
            
        lat = entry.get('latitude', 0)
        lon = entry.get('longitude', 0)
        alt = entry.get('altitude', 0)
        
        # Sequential filename for chronological ordering
        # Format: IMG_XXXXX.jpg (WebODM friendly format)
        filename = f"IMG_{seq_num:05d}.jpg"
        filepath = os.path.join(output_dir, filename)
        
        # Save as JPEG with high quality
        cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
        
        # Add GPS EXIF metadata
        if HAS_PIEXIF:
            try:
                exif_bytes = create_gps_exif(lat, lon, alt)
                if exif_bytes:
                    piexif.insert(exif_bytes, filepath)
            except Exception as e:
                print(f"  Warning: Could not add EXIF to {filename}: {e}")
        
        saved += 1
        
        if saved % 50 == 0:
            print(f"  Saved {saved}/{len(frame_entries)} frames...")
    
    return saved


def inject_gps_to_existing_images(images_dir: str, frame_entries: list[dict]) -> int:
    """Inject GPS EXIF metadata into already-extracted images.
    
    Matches images by sequence number (IMG_00001.jpg corresponds to 
    frame_entries[0], IMG_00002.jpg to frame_entries[1], etc.)
    
    Args:
        images_dir: Directory containing IMG_XXXXX.jpg files
        frame_entries: List of telemetry entries (sorted chronologically)
        
    Returns:
        Number of images updated
    """
    if not HAS_PIEXIF:
        print("ERROR: piexif is not installed. Install with: pip install piexif")
        return 0
    
    import re
    
    # Find all IMG_XXXXX.jpg files
    image_files = sorted([
        f for f in os.listdir(images_dir) 
        if re.match(r'IMG_\d{5}\.jpg', f, re.IGNORECASE)
    ])
    
    print(f"Found {len(image_files)} images in {images_dir}")
    print(f"Have {len(frame_entries)} telemetry entries")
    
    if len(image_files) != len(frame_entries):
        print(f"WARNING: Image count ({len(image_files)}) != telemetry count ({len(frame_entries)})")
        print("Will match by sequence number up to the minimum count")
    
    updated = 0
    for i, filename in enumerate(image_files):
        if i >= len(frame_entries):
            print(f"  No telemetry for {filename}, skipping")
            break
            
        entry = frame_entries[i]
        lat = entry.get('latitude', 0)
        lon = entry.get('longitude', 0)
        alt = entry.get('altitude', 0)
        
        filepath = os.path.join(images_dir, filename)
        
        try:
            exif_bytes = create_gps_exif(lat, lon, alt)
            if exif_bytes:
                piexif.insert(exif_bytes, filepath)
                updated += 1
                
                if updated % 50 == 0:
                    print(f"  Updated {updated}/{len(image_files)} images...")
        except Exception as e:
            print(f"  Error updating {filename}: {e}")
    
    return updated


def main():
    """Main entry point."""
    print("=" * 60)
    print("FRAME EXTRACTION FOR WEBODM")
    print("=" * 60)
    
    # Configuration
    video_path, telemetry_path = _get_config_paths()
    telemetry_path, output_dir, ALT_OFFSET, MIN_ADJUSTED_ALT, MAX_BANK_ANGLE = _get_output_settings(
        telemetry_path
    )
    
    print(f"\nVideo: {video_path}")
    print(f"Telemetry: {telemetry_path}")
    print(f"Output: {output_dir}")
    
    # Check for piexif
    if not HAS_PIEXIF:
        print("\n⚠️  piexif not installed - GPS metadata will NOT be embedded")
        print("   Install with: pip install piexif")
    
    # Load telemetry
    print("\nLoading telemetry...")
    telemetry = load_telemetry(telemetry_path)
    print(f"Loaded {len(telemetry)} telemetry entries")
    
    # Filter frames
    print("\nFiltering frames...")
    filtered = filter_frames(telemetry, 
                            alt_offset=ALT_OFFSET,
                            min_adjusted_alt=MIN_ADJUSTED_ALT,
                            max_bank_angle=MAX_BANK_ANGLE)
    print(f"Frames passing filters: {len(filtered)} of {len(telemetry)}")
    
    if not filtered:
        print("\nNo frames match the criteria. Try adjusting parameters.")
        return
    
    # Show sample
    print("\nSample filtered frames (chronological order):")
    for i, entry in enumerate(filtered[:5]):
        print(f"  {i+1}. Frame {entry['frame_number']}: "
              f"raw={entry['altitude']:.1f}m, "
              f"adjusted={entry['adjusted_alt']:.1f}m, "
              f"bank={entry['bank_angle']:.1f}°, "
              f"time={entry.get('timestamp_ms', 0)/1000:.1f}s")
    
    # Extract and save
    print("\n" + "=" * 40)
    saved = extract_and_save_frames(str(video_path), filtered, str(output_dir))
    
    print("\n" + "=" * 60)
    print(f"COMPLETE: Saved {saved} frames to {output_dir}")
    if HAS_PIEXIF:
        print("GPS EXIF metadata embedded in all images")
    print("=" * 60)


def inject_only():
    """Run GPS injection on existing images."""
    print("=" * 60)
    print("GPS METADATA INJECTION")
    print("=" * 60)
    
    _, telemetry_path = _get_config_paths()
    telemetry_path, output_dir, ALT_OFFSET, MIN_ADJUSTED_ALT, MAX_BANK_ANGLE = _get_output_settings(
        telemetry_path
    )
    
    print(f"\nTelemetry: {telemetry_path}")
    print(f"Images dir: {output_dir}")
    
    if not HAS_PIEXIF:
        print("\nERROR: piexif is not installed!")
        print("Install with: pip install piexif")
        return
    
    # Load and filter telemetry (same as extraction)
    print("\nLoading telemetry...")
    telemetry = load_telemetry(telemetry_path)
    print(f"Loaded {len(telemetry)} telemetry entries")
    
    print("\nFiltering frames...")
    filtered = filter_frames(telemetry, 
                            alt_offset=ALT_OFFSET,
                            min_adjusted_alt=MIN_ADJUSTED_ALT,
                            max_bank_angle=MAX_BANK_ANGLE)
    print(f"Frames passing filters: {len(filtered)}")
    
    if not filtered:
        print("\nNo telemetry entries match the criteria.")
        return
    
    # Inject GPS
    print("\nInjecting GPS metadata...")
    updated = inject_gps_to_existing_images(str(output_dir), filtered)
    
    print("\n" + "=" * 60)
    print(f"COMPLETE: Updated {updated} images with GPS metadata")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract frames for WebODM with GPS metadata")
    parser.add_argument("--inject-only", action="store_true",
                       help="Only inject GPS metadata into existing images (no extraction)")
    args = parser.parse_args()
    
    if args.inject_only:
        inject_only()
    else:
        main()
