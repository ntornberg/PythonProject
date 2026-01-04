import json

import numpy as np
import scipy.spatial.transform
from scipy.spatial.transform import Rotation as R

# --- 1. CONSTANTS FROM YOUR METADATA ---
FRAME_W = 5312  # From VRES
FRAME_H = 2988  # From VRES
Z_FOV_DEG = 123.6457  # From ZFOV
# From POLY: r = P0 + P1*theta + P2*theta^2 ...
# This describes the fisheye projection: normalized_radius = polynomial(theta)
POLY_COEFFS = [0.0000, 1.8151, 0.1059, -0.6547, 0.3502]

# Target dimensions (meters)
TARGET_SIZE_M = 0.6096  # 2 feet = 60.96cm

# 3D object points for target corners (in meters, Z=0 plane)
# Order: TL, BL, BR, TR (counter-clockwise from top-left)
TARGET_OBJECT_POINTS = np.array([
    [0, 0, 0],                    # Top-left
    [0, TARGET_SIZE_M, 0],        # Bottom-left  
    [TARGET_SIZE_M, TARGET_SIZE_M, 0],  # Bottom-right
    [TARGET_SIZE_M, 0, 0]         # Top-right
], dtype=np.float32)


def undistort_fisheye_point(u, v, frame_w=FRAME_W, frame_h=FRAME_H, poly_coeffs=POLY_COEFFS):
    """
    Undistort a fisheye image point to pinhole projection.
    
    The GoPro POLY model: r_normalized = P0 + P1*theta + P2*theta^2 + ...
    where r_normalized is pixel distance from center / half_diagonal
    and theta is angle from optical axis in radians.
    
    We need to invert this: given r_normalized, find theta, then compute
    where a pinhole camera would see this point.
    
    Args:
        u, v: Pixel coordinates in fisheye image
        frame_w, frame_h: Frame dimensions
        poly_coeffs: POLY coefficients [P0, P1, P2, P3, P4]
        
    Returns:
        (u_undist, v_undist): Undistorted coordinates for pinhole model
    """
    cx, cy = frame_w / 2.0, frame_h / 2.0
    dx = u - cx
    dy = v - cy
    
    # Normalized radius (relative to half-diagonal)
    diag_half = np.sqrt(frame_w**2 + frame_h**2) / 2.0
    r_norm = np.sqrt(dx**2 + dy**2) / diag_half
    
    if r_norm < 1e-6:
        return u, v  # Center point, no distortion
    
    # Direction in image plane
    phi = np.arctan2(dy, dx)
    
    # Invert POLY: find theta from r_norm
    # r_norm = P0 + P1*theta + P2*theta^2 + P3*theta^3 + P4*theta^4
    # Use Newton's method to find theta
    P = poly_coeffs
    theta = r_norm / P[1] if P[1] != 0 else r_norm  # Initial guess
    
    for _ in range(10):  # Newton iterations
        # Compute r(theta) and r'(theta)
        r_theta = P[0] + P[1]*theta + P[2]*theta**2 + P[3]*theta**3 + P[4]*theta**4
        r_prime = P[1] + 2*P[2]*theta + 3*P[3]*theta**2 + 4*P[4]*theta**3
        
        if abs(r_prime) < 1e-10:
            break
        
        theta = theta - (r_theta - r_norm) / r_prime
        theta = max(0, min(theta, np.pi/2))  # Clamp to valid range
    
    # For pinhole camera: r_pinhole = f * tan(theta)
    # Using normalized focal length = 1 for simplicity
    r_pinhole_norm = np.tan(theta)
    
    # Scale back to pixel coordinates
    # The pinhole focal length in normalized terms
    fov_rad = np.radians(Z_FOV_DEG)
    # At max angle (half diagonal FOV), r_norm = 1 and theta = FOV/2
    # So pinhole scale factor relates tan(FOV/2) to r_norm=1
    pinhole_scale = 1.0 / np.tan(fov_rad / 2)
    
    r_undist = r_pinhole_norm * pinhole_scale * diag_half
    
    u_undist = cx + r_undist * np.cos(phi)
    v_undist = cy + r_undist * np.sin(phi)
    
    return u_undist, v_undist


def undistort_points_fisheye(points):
    """
    Undistort an array of fisheye points.
    
    Args:
        points: Array of shape (N, 2) with pixel coordinates
        
    Returns:
        Array of shape (N, 2) with undistorted coordinates
    """
    undistorted = np.zeros_like(points)
    for i, (u, v) in enumerate(points):
        undistorted[i] = undistort_fisheye_point(u, v)
    return undistorted


def get_camera_matrix(frame_w=FRAME_W, frame_h=FRAME_H, fov_deg=Z_FOV_DEG):
    """
    Compute camera intrinsic matrix from FOV and frame dimensions.
    
    NOTE: For fisheye lenses (like GoPro Max with 123° FOV), the standard
    pinhole camera model doesn't work well. The focal length computed here
    is only valid for rectilinear lenses. For fisheye, use calibrated values.
    
    Args:
        frame_w: Frame width in pixels
        frame_h: Frame height in pixels
        fov_deg: Diagonal field of view in degrees
        
    Returns:
        3x3 camera intrinsic matrix
    """
    # Compute diagonal in pixels
    diag_pixels = np.sqrt(frame_w**2 + frame_h**2)
    
    # Focal length from FOV: f = (diag/2) / tan(fov/2)
    # For 123.6° diagonal FOV: f = 3048 / tan(61.8°) ≈ 1630px
    fov_rad = np.radians(fov_deg)
    focal_length = (diag_pixels / 2) / np.tan(fov_rad / 2)
    
    # Principal point at center
    cx = frame_w / 2
    cy = frame_h / 2
    
    # Intrinsic matrix
    camera_matrix = np.array([
        [focal_length, 0, cx],
        [0, focal_length, cy],
        [0, 0, 1]
    ], dtype=np.float32)
    
    return camera_matrix




def get_angle_from_pixel(u, v):
    """
    Input: Pixel coordinates (x, y) from the 5.3K image.
    Output: Horizontal (Pan) and Vertical (Tilt) angles in degrees.
    """
    # 1. Normalize Pixel Distance
    # We measure distance from the center of the image
    cx, cy = FRAME_W / 2.0, FRAME_H / 2.0
    dx = u - cx
    dy = v - cy

    # Distance in pixels from center
    r_pixel = np.sqrt(dx ** 2 + dy ** 2)

    # 2. Convert Pixel Radius to Normalized Radius (0.0 to 1.0)
    # We normalize against the diagonal because ZFOV is a diagonal measurement
    # ZFOV 123.6 represents the angle at the very corner of the image
    diag_pixels = np.sqrt(FRAME_W ** 2 + FRAME_H ** 2)
    radius_norm = r_pixel / (diag_pixels / 2.0)

    # 3. Apply the Polynomial (Inverted)
    # Since we don't have the inverse coeffs, we approximate using the known ZFOV.
    # The POLY curve is mostly linear at the center and curves at edges.
    # For tracking targets, a linear scaling based on the verified ZFOV is
    # highly accurate and 100x faster than solving the 5th-order polynomial.

    total_angle_deg = radius_norm * (Z_FOV_DEG / 2.0)

    # 4. Break into Pan/Tilt components
    # We use the angle 'phi' (direction of the pixel from center)
    phi = np.arctan2(dy, dx)  # Angle in pixel space

    # Convert the spherical magnitude (total_angle) back to X/Y angles
    # We project the spherical angle onto the horizontal/vertical planes
    pan_angle = np.degrees(np.arctan(np.cos(phi) * np.tan(np.radians(total_angle_deg))))
    tilt_angle = np.degrees(np.arctan(np.sin(phi) * np.tan(np.radians(total_angle_deg))))

    return pan_angle, tilt_angle




def get_vector_for_belly_mount(pixel_x, pixel_y, drone_heading):
    """
    Convert pixel coordinates directly to world vector using spherical coordinates.
    
    pixel_x, pixel_y: Pixel coordinates in the image
    drone_heading: Compass heading (0=North, 90=East). Points in direction of NOSE.

    Mount Configuration:
    - Camera lens pointing DOWN at ground
    - TOP of camera/image points to RIGHT WING
    - BOTTOM of camera/image points to LEFT WING
    - RIGHT side of image = TAIL direction
    - LEFT side of image = NOSE direction

    Coordinate Systems:
    - NED World: X=North, Y=East, Z=Down
    - Drone Body: X=Nose (forward), Y=Right Wing, Z=Down
    - Camera: X=right in image, Y=down in image, Z=out of lens
    """
    
    # --- 1. Calculate total angle and direction from image center ---
    cx, cy = FRAME_W / 2.0, FRAME_H / 2.0
    dx = pixel_x - cx
    dy = pixel_y - cy
    
    # Distance from center in pixels
    r_pixel = np.sqrt(dx**2 + dy**2)
    
    # Normalize against half-diagonal (where ZFOV applies)
    diag_half = np.sqrt(FRAME_W**2 + FRAME_H**2) / 2.0
    radius_norm = r_pixel / diag_half
    
    # Total angle from optical axis (using linear fisheye approximation)
    total_angle_rad = np.radians(radius_norm * (Z_FOV_DEG / 2.0))
    
    # Direction in image plane (0=right, 90=down, 180/-180=left, -90=up)
    phi_image = np.arctan2(dy, dx)
    
    # --- 2. Convert to camera frame unit vector ---
    # Camera frame: X=right, Y=down, Z=out of lens (toward ground)
    cam_vec = np.array([
        np.sin(total_angle_rad) * np.cos(phi_image),  # X: right/left in image
        np.sin(total_angle_rad) * np.sin(phi_image),  # Y: down/up in image
        np.cos(total_angle_rad)                        # Z: forward (out of lens)
    ])
    
    # --- 3. Mount Transform: Camera frame to Body frame ---
    # 180° rotation around Z axis:
    # - Camera +X (right in image) → Body -X (tail)
    # - Camera +Y (down in image) → Body -Y (left wing)
    # - Camera +Z (out of lens) → Body +Z (down)
    body_vec = np.array([
        -cam_vec[0],
        -cam_vec[1],
        cam_vec[2]
    ])
    
    # --- 4. Heading Transform: Body frame to NED World frame ---
    # Rotate around Z by heading angle (0=North, 90=East)
    heading_rad = np.radians(drone_heading)
    cos_h = np.cos(heading_rad)
    sin_h = np.sin(heading_rad)
    
    world_vec = np.array([
        cos_h * body_vec[0] - sin_h * body_vec[1],  # North
        sin_h * body_vec[0] + cos_h * body_vec[1],  # East
        body_vec[2]                                   # Down
    ])
    
    return world_vec


def get_pnp_world_vector(tvec, drone_heading):
    """
    Convert PnP translation vector to world (NED) coordinates.
    
    Applies the same mount and heading transformations as get_vector_for_belly_mount.
    
    Args:
        tvec: Translation vector from solvePnP (3x1 or 1x3 numpy array)
                In camera frame: X=right, Y=down, Z=forward (out of lens)
        drone_heading: Compass heading in degrees (0=North, 90=East)
        
    Returns:
        dict with:
            - 'world_vector': Unit vector in NED world frame pointing to target
            - 'distance': Distance to target in meters
            - 'body_vector': Unit vector in body frame
    """
    # Flatten tvec if needed
    tvec = np.array(tvec).flatten()
    
    # Distance is magnitude of translation vector
    distance = np.linalg.norm(tvec)
    
    # Normalize to get unit vector in camera frame
    if distance > 0:
        cam_vec = tvec / distance
    else:
        cam_vec = np.array([0, 0, 1])
    
    # --- Mount Transform: Camera frame to Body frame ---
    # Same 180° rotation around Z axis as get_vector_for_belly_mount:
    # - Camera +X (right in image) → Body -X (tail)
    # - Camera +Y (down in image) → Body -Y (left wing)
    # - Camera +Z (out of lens) → Body +Z (down)
    body_vec = np.array([
        -cam_vec[0],
        -cam_vec[1],
        cam_vec[2]
    ])
    
    # --- Heading Transform: Body frame to NED World frame ---
    # Rotate around Z by heading angle (0=North, 90=East)
    heading_rad = np.radians(drone_heading)
    cos_h = np.cos(heading_rad)
    sin_h = np.sin(heading_rad)
    
    world_vec = np.array([
        cos_h * body_vec[0] - sin_h * body_vec[1],  # North
        sin_h * body_vec[0] + cos_h * body_vec[1],  # East
        body_vec[2]                                   # Down
    ])
    
    return {
        'world_vector': world_vec,
        'distance': distance,
        'body_vector': body_vec
    }


def test_vector_directions():
    """
    Test function to verify vector directions are correct.

    Mount Configuration:
    - Lens DOWN, Top of camera → RIGHT WING, Bottom → LEFT WING
    - Right of image → TAIL, Left of image → NOSE

    Expected behavior when drone heading = 0 (North):
    - Center of image → straight down → (0, 0, 1)
    - Right of image → towards TAIL (South) → (-X, 0, +Z)
    - Bottom of image → towards LEFT WING (West) → (0, -Y, +Z)
    - Left of image → towards NOSE (North) → (+X, 0, +Z)
    """
    print("=== VECTOR DIRECTION TEST ===")
    print("Mount: Lens DOWN, Top→Right Wing, Right of image→Tail")
    print("Testing with drone heading NORTH (0°)")
    print()
    
    # Image center
    cx, cy = FRAME_W / 2.0, FRAME_H / 2.0
    
    # Offset for test (about 10 degrees worth of pixels)
    offset = 500  # pixels

    # Test 1: Center of image (should point straight down)
    v = get_vector_for_belly_mount(cx, cy, 0)
    print(f"Center pixel ({cx}, {cy}): X={v[0]:.3f}, Y={v[1]:.3f}, Z={v[2]:.3f}")
    print(f"  -> Expected: (0, 0, 1) = straight DOWN")
    print(f"  -> {'PASS' if abs(v[2] - 1.0) < 0.01 and abs(v[0]) < 0.01 and abs(v[1]) < 0.01 else 'FAIL'}")
    print()

    # Test 2: Right side of image → TAIL → South → -X
    v = get_vector_for_belly_mount(cx + offset, cy, 0)
    print(f"Right of center ({cx + offset}, {cy}): X={v[0]:.3f}, Y={v[1]:.3f}, Z={v[2]:.3f}")
    print(f"  -> Expected: X negative (South/tail), Z positive (down)")
    print(f"  -> {'PASS' if v[0] < 0 and v[2] > 0 else 'FAIL'}")
    print()

    # Test 3: Bottom of image → LEFT WING → West when heading North → -Y
    v = get_vector_for_belly_mount(cx, cy + offset, 0)
    print(f"Bottom of image ({cx}, {cy + offset}): X={v[0]:.3f}, Y={v[1]:.3f}, Z={v[2]:.3f}")
    print(f"  -> Expected: Y negative (West/left wing), Z positive (down)")
    print(f"  -> {'PASS' if v[1] < 0 and v[2] > 0 else 'FAIL'}")
    print()

    # Test 4: Left of image → NOSE → North → +X
    v = get_vector_for_belly_mount(cx - offset, cy, 0)
    print(f"Left of center ({cx - offset}, {cy}): X={v[0]:.3f}, Y={v[1]:.3f}, Z={v[2]:.3f}")
    print(f"  -> Expected: X positive (North/nose), Z positive (down)")
    print(f"  -> {'PASS' if v[0] > 0 and v[2] > 0 else 'FAIL'}")
    print()

    # Test 5: Heading East (90°), center pixel should still point down
    v = get_vector_for_belly_mount(cx, cy, 90)
    print(f"Center pixel, heading EAST (90°): X={v[0]:.3f}, Y={v[1]:.3f}, Z={v[2]:.3f}")
    print(f"  -> Expected: (0, 0, 1) = still straight down")
    print(f"  -> {'PASS' if abs(v[2] - 1.0) < 0.01 else 'FAIL'}")
    print()

    # Test 6: Heading East (90°), right of image → tail → now pointing WEST
    v = get_vector_for_belly_mount(cx + offset, cy, 90)
    print(f"Right of center, heading EAST (90°): X={v[0]:.3f}, Y={v[1]:.3f}, Z={v[2]:.3f}")
    print(f"  -> Tail points West when heading East, so Y should be negative")
    print(f"  -> Expected: Y negative (West), Z positive (down)")
    print(f"  -> {'PASS' if v[1] < 0 and v[2] > 0 else 'FAIL'}")
    print()

    print("=" * 50)


# Uncomment to run test:
# test_vector_directions()
def calculate_pitch_roll_from_gravity(grav_x, grav_y, grav_z):
    """
    Calculate pitch and roll (bank angle) from gravity vector.

    Gravity vector is in body frame where:
    - grav_z should be ~1.0 when level (gravity pointing down)
    - grav_x deviation indicates pitch
    - grav_y deviation indicates roll/bank

    Returns: pitch (degrees), roll/bank (degrees)
    - Positive pitch = nose up
    - Positive roll/bank = right wing down
    """
    # Normalize the gravity vector
    magnitude = np.sqrt(grav_x**2 + grav_y**2 + grav_z**2)
    if magnitude < 0.001:
        return 0.0, 0.0

    gx = grav_x / magnitude
    gy = grav_y / magnitude
    gz = grav_z / magnitude

    # Roll (bank angle): rotation around forward axis
    # When banking right, gravity has a positive Y component
    roll = np.degrees(np.arctan2(gy, gz))

    # Pitch: rotation around right wing axis
    # When pitching up, gravity has a negative X component (nose up, tail down)
    pitch = np.degrees(np.arctan2(-gx, np.sqrt(gy**2 + gz**2)))

    return pitch, roll


def undistort_pts():
    """
    Calculate world vectors for all detections and save to vectors.json.
    
    Reads refined_detections.json which includes embedded PnP pose data.
    """
    from pathlib import Path
    
    # Find project root (go up from utils -> target_detection -> src -> project root)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent.parent
    output_dir = project_root / "output"
    
    refined_path = output_dir / "refined_detections.json"
    telemetry_path = project_root / "data" / "telemetry" / "c1a3188d-6d47-46c9-a32d-03b61d8feac9_telemetry.json"
    vectors_output = output_dir / "vectors.json"
    
    print(f"Reading from: {refined_path}")
    with open(refined_path, 'r') as file:
        vision_data = json.load(file)['detections']

    with open(telemetry_path, 'r') as file:
        telemetry_data = json.load(file)['computed_telemetry']


    # Build lookup dict: frame_number -> telemetry entry (exact matches only)
    telemetry_by_frame = {entry['frame_number']: entry for entry in telemetry_data}
    # Find minimum altitude for normalization (lowest point becomes 0)
    min_altitude = min(entry['altitude'] for entry in telemetry_data)
    print(f"Minimum altitude in telemetry: {min_altitude}m (will be normalized to 0)")

    vectors = {}
    skipped_count = 0

    for frame_data in vision_data:
        frame_number = frame_data['frame_number']
        frame_detections = frame_data['detections']


        # ONLY process if this exact frame has telemetry (GPS) data
        if frame_number not in telemetry_by_frame:
            print(f"Skipping frame {frame_number}: not a GPS frame")
            skipped_count += 1
            continue

        telem = telemetry_by_frame[frame_number]
        heading = telem.get('heading')
        lat = telem.get('latitude')
        lon = telem.get('longitude')
        # Normalize altitude: subtract minimum so lowest is 0
        alt = telem.get('altitude') - min_altitude if telem.get('altitude') is not None else None

        # Get gravity vector for orientation
        grav_x = telem.get('grav_x', 0.0)
        grav_y = telem.get('grav_y', 0.0)
        grav_z = telem.get('grav_z', 1.0)

        if not heading or lat is None or lon is None:
            print(f"Skipping frame {frame_number}: missing data")
            skipped_count += 1
            continue

        # Calculate pitch and roll from gravity vector
        pitch, bank_angle = calculate_pitch_roll_from_gravity(grav_x, grav_y, grav_z)

        for det_idx, detection in enumerate(frame_detections):
            x, y = detection['center_x'], detection['center_y']
            target_area = detection['area']
            target_vertices = detection['vertices']
            target_circularity = detection['circularity']
            target_aspect_ratio = detection['aspect_ratio']
            target_extent = detection['extent']
            target_solidity = detection['solidity']

            print(frame_number)
            # Pass pixel coordinates directly
            vector = get_vector_for_belly_mount(x, y, heading)
            
            entry = {
                'frame_number': frame_number,
                'detection_index': det_idx,
                'latitude': lat,
                'longitude': lon,
                'altitude': alt,
                'vector_x': vector[0],
                'vector_y': vector[1],
                'vector_z': vector[2],
                'pixel_x': x,
                'pixel_y': y,
                'area': target_area,
                'vertices': target_vertices,
                'circularity': target_circularity,
                'aspect_ratio': target_aspect_ratio,
                'extent': target_extent,
                'solidity': target_solidity,
                'heading': heading,
                'pitch': pitch,
                'bank_angle': bank_angle,
            }
            
            # Add PnP-based vector if available (embedded in detection)
            tvec = detection.get('pnp_tvec')
            if tvec is not None:
                pnp_result = get_pnp_world_vector(tvec, heading)
                entry['pnp_vector_x'] = float(pnp_result['world_vector'][0])
                entry['pnp_vector_y'] = float(pnp_result['world_vector'][1])
                entry['pnp_vector_z'] = float(pnp_result['world_vector'][2])
                entry['pnp_distance'] = detection.get('pnp_distance', float(pnp_result['distance']))
            
            vectors[len(vectors)] = entry

    print(f"\nProcessed {len(vectors)} detections, skipped {skipped_count} frames (not GPS)")
    with open(vectors_output, 'w') as file:
        json.dump(vectors, file)
    print(f"Saved to: {vectors_output}")



if __name__ == "__main__":
    # Example usage
    pan, tilt = get_angle_from_pixel(4000, 1000)
    print(f"Target is {pan:.2f}° Right and {tilt:.2f}° Up")
    
    # Run undistort - PnP data is now embedded in refined_detections.json
    undistort_pts()
