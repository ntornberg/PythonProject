import json

import numpy as np

# Image params
FRAME_W = 5312
FRAME_H = 2988
Z_FOV_DEG = 123.6


def get_angle_from_pixel(u, v):
    cx, cy = FRAME_W / 2.0, FRAME_H / 2.0
    dx = u - cx
    dy = v - cy
    r_pixel = np.sqrt(dx ** 2 + dy ** 2)
    diag_pixels = np.sqrt(FRAME_W ** 2 + FRAME_H ** 2)
    radius_norm = r_pixel / (diag_pixels / 2.0)
    total_angle_deg = radius_norm * (Z_FOV_DEG / 2.0)
    phi = np.arctan2(dy, dx)
    pan_angle = np.degrees(np.arctan(np.cos(phi) * np.tan(np.radians(total_angle_deg))))
    tilt_angle = np.degrees(np.arctan(np.sin(phi) * np.tan(np.radians(total_angle_deg))))
    return pan_angle, tilt_angle

# Load target GPS locations
targets = {
    "T1": (35.76796389, -78.66291944),
    "T2": (35.76794722, -78.66313056),
    "T3": (35.76800556, -78.66298611),
    "T4": (35.76801667, -78.66284167),
    "T5": (35.76795833, -78.66280278),
}

# Load first detection
det = json.load(open("refined_detections.json"))["detections"][0]
frame_num = det["frame_number"]
x, y = det["detections"][0]["center_x"], det["detections"][0]["center_y"]

# Load telemetry
telem = json.load(open("c1a3188d-6d47-46c9-a32d-03b61d8feac9_telemetry.json"))["computed_telemetry"]
closest = min(telem, key=lambda t: abs(t["frame_number"] - frame_num))

print(f"Frame: {frame_num}")
print(f"Detection pixel: ({x}, {y})")
print(f"Image center: ({FRAME_W/2}, {FRAME_H/2})")
print(f"dx={x - FRAME_W/2:.1f}, dy={y - FRAME_H/2:.1f}")
print(f"Drone position: lat={closest['latitude']}, lon={closest['longitude']}, alt={closest['altitude']}m")
print(f"Heading: {closest['heading']} degrees")

pan, tilt = get_angle_from_pixel(x, y)
print(f"Pan: {pan:.2f} deg, Tilt: {tilt:.2f} deg")

# Calculate expected direction to each target
drone_lat = closest['latitude']
drone_lon = closest['longitude']

print("\n--- Expected directions to targets ---")
for name, (t_lat, t_lon) in targets.items():
    dlat = t_lat - drone_lat
    dlon = t_lon - drone_lon
    # At this latitude, rough conversion
    meters_per_deg_lat = 111000
    meters_per_deg_lon = 111000 * np.cos(np.radians(drone_lat))

    dx_m = dlon * meters_per_deg_lon  # East positive
    dy_m = dlat * meters_per_deg_lat  # North positive

    # Bearing from drone to target (0=North, 90=East)
    bearing = np.degrees(np.arctan2(dx_m, dy_m)) % 360

    # Relative to drone heading
    relative_bearing = (bearing - closest['heading']) % 360
    if relative_bearing > 180:
        relative_bearing -= 360

    print(f"{name}: bearing={bearing:.1f}deg, relative to heading={relative_bearing:.1f}deg")

# Now check what the vector output says
vec = json.load(open("vectors.json"))["0"]
print("\n--- Generated vector ---")
print(f"X (North): {vec['vector_x']:.4f}")
print(f"Y (East): {vec['vector_y']:.4f}")
print(f"Z (Down): {vec['vector_z']:.4f}")

# Convert vector to bearing
vec_bearing = np.degrees(np.arctan2(vec['vector_y'], vec['vector_x'])) % 360
print(f"Vector bearing: {vec_bearing:.1f} degrees")

# Manually trace through the vector calculation
print("\n--- Manual vector trace ---")
heading = closest['heading']
print(f"Heading: {heading:.2f} degrees")

# In body frame:
# -pan (left in image) should point toward NOSE (+X body)
# +tilt (bottom of image) should point toward LEFT WING (-Y body)
pan_rad = np.radians(pan)
tilt_rad = np.radians(tilt)

cam_x = np.sin(pan_rad) * np.cos(tilt_rad)  # Right in image
cam_y = np.sin(tilt_rad)                     # Down in image
cam_z = np.cos(pan_rad) * np.cos(tilt_rad)  # Out of lens

print(f"Camera vector: X={cam_x:.4f}, Y={cam_y:.4f}, Z={cam_z:.4f}")

# Mount transform: 180 deg rotation around Z
body_x = -cam_x  # Right in image -> tail -> body -X, so left in image -> nose -> body +X
body_y = -cam_y  # Down in image -> left wing -> body -Y
body_z = cam_z   # Out of lens -> down -> body +Z

print(f"Body vector: X={body_x:.4f}, Y={body_y:.4f}, Z={body_z:.4f}")
print("  Body X+ = Nose, Body Y+ = Right Wing, Body Z+ = Down")

# Expected: pan=-51.83 (left of image) -> toward nose -> body X should be POSITIVE
# Expected: tilt=+29.98 (bottom of image) -> toward left wing -> body Y should be NEGATIVE
print(f"  Pan={pan:.1f} (left) => expecting body_x positive: {'PASS' if body_x > 0 else 'FAIL'}")
print(f"  Tilt={tilt:.1f} (bottom) => expecting body_y negative: {'PASS' if body_y < 0 else 'FAIL'}")

# Heading rotation to world (NED)
heading_rad = np.radians(heading)
cos_h = np.cos(heading_rad)
sin_h = np.sin(heading_rad)

world_x = cos_h * body_x - sin_h * body_y  # North
world_y = sin_h * body_x + cos_h * body_y  # East
world_z = body_z                            # Down

print(f"World vector: X={world_x:.4f}, Y={world_y:.4f}, Z={world_z:.4f}")

world_bearing = np.degrees(np.arctan2(world_y, world_x)) % 360
print(f"World bearing: {world_bearing:.1f} degrees")

# Calculate relative bearing (relative to heading)
relative = (world_bearing - heading) % 360
if relative > 180:
    relative -= 360
print(f"Relative to heading: {relative:.1f} degrees")

print("Expected bearing to targets: 122-145 degrees")
print("Expected relative to targets: -8 to -31 degrees")
print(f"Difference from T1 (130.4): {world_bearing - 130.4:.1f} degrees")

# The key check: is the relative bearing matching what we expect from pan angle?
print("\n--- Key consistency check ---")
print(f"Pan angle: {pan:.1f} degrees (negative = left of center = toward nose)")
print(f"Relative bearing of vector: {relative:.1f} degrees")
print("These should roughly match if mount is correct...")

# Test alternative: what if top of image points to LEFT wing?
print("\n--- Testing ALTERNATIVE mount (top -> LEFT wing) ---")
# In this case:
# Right in image -> tail -> body -X (same)
# Down in image -> RIGHT wing -> body +Y (DIFFERENT!)
body_x_alt = -cam_x  # Right in image -> tail -> body -X
body_y_alt = cam_y   # Down in image -> right wing -> body +Y (changed sign!)
body_z_alt = cam_z   # Out of lens -> down -> body +Z

print(f"Alt Body vector: X={body_x_alt:.4f}, Y={body_y_alt:.4f}, Z={body_z_alt:.4f}")

world_x_alt = cos_h * body_x_alt - sin_h * body_y_alt
world_y_alt = sin_h * body_x_alt + cos_h * body_y_alt
world_z_alt = body_z_alt

world_bearing_alt = np.degrees(np.arctan2(world_y_alt, world_x_alt)) % 360
relative_alt = (world_bearing_alt - heading) % 360
if relative_alt > 180:
    relative_alt -= 360

print(f"Alt World vector: X={world_x_alt:.4f}, Y={world_y_alt:.4f}, Z={world_z_alt:.4f}")
print(f"Alt World bearing: {world_bearing_alt:.1f} degrees")
print(f"Alt Relative to heading: {relative_alt:.1f} degrees")
print("Expected relative: -8 to -31 degrees")

# Test: what if LEFT of image -> TAIL (horizontal flip)?
print("\n--- Testing mount with LEFT->TAIL (flip pan) ---")
# Left in image -> tail -> body -X
# So: cam_x sign stays but body transform flips it: left (-cam_x) -> tail (-X), right (+cam_x) -> nose (+X)
# Actually simpler: just flip the pan sign interpretation
body_x_flip = cam_x   # Right in image -> nose -> body +X (flipped!)
body_y_flip = -cam_y  # Down in image -> left wing -> body -Y (same)
body_z_flip = cam_z   # Out of lens -> down -> body +Z

print(f"Flip Body vector: X={body_x_flip:.4f}, Y={body_y_flip:.4f}, Z={body_z_flip:.4f}")

world_x_flip = cos_h * body_x_flip - sin_h * body_y_flip
world_y_flip = sin_h * body_x_flip + cos_h * body_y_flip
world_z_flip = body_z_flip

world_bearing_flip = np.degrees(np.arctan2(world_y_flip, world_x_flip)) % 360
relative_flip = (world_bearing_flip - heading) % 360
if relative_flip > 180:
    relative_flip -= 360

print(f"Flip World vector: X={world_x_flip:.4f}, Y={world_y_flip:.4f}, Z={world_z_flip:.4f}")
print(f"Flip World bearing: {world_bearing_flip:.1f} degrees")
print(f"Flip Relative to heading: {relative_flip:.1f} degrees")
print("Expected relative: -8 to -31 degrees")


# Test: what if tilt sign should be inverted?
print("\n--- Testing FLIPPED TILT (top of image = +tilt) ---")
# Original mount but with tilt negated
cam_y_negtilt = -np.sin(tilt_rad)  # Invert tilt
body_x_negtilt = -cam_x
body_y_negtilt = -cam_y_negtilt

world_x_negtilt = cos_h * body_x_negtilt - sin_h * body_y_negtilt
world_y_negtilt = sin_h * body_x_negtilt + cos_h * body_y_negtilt

world_bearing_negtilt = np.degrees(np.arctan2(world_y_negtilt, world_x_negtilt)) % 360
relative_negtilt = (world_bearing_negtilt - heading) % 360
if relative_negtilt > 180:
    relative_negtilt -= 360

print(f"NegTilt World bearing: {world_bearing_negtilt:.1f} degrees")
print(f"NegTilt Relative to heading: {relative_negtilt:.1f} degrees")

# Test: flip BOTH pan and tilt
print("\n--- Testing BOTH flipped (right->nose, top->left wing) ---")
body_x_both = cam_x    # Right -> nose
body_y_both = cam_y_negtilt  # With tilt negated

world_x_both = cos_h * body_x_both - sin_h * body_y_both
world_y_both = sin_h * body_x_both + cos_h * body_y_both

world_bearing_both = np.degrees(np.arctan2(world_y_both, world_x_both)) % 360
relative_both = (world_bearing_both - heading) % 360
if relative_both > 180:
    relative_both -= 360

print(f"Both World bearing: {world_bearing_both:.1f} degrees")
print(f"Both Relative to heading: {relative_both:.1f} degrees")
print("Expected relative: -8 to -31 degrees")

# Additional debugging: what angle SHOULD give us the expected bearing?
print("\n--- Reverse calculation: what pan/tilt would give expected bearing? ---")
# If target is at relative bearing -23 degrees (T1), what pan should that be?
# For a belly mount, looking down, the horizontal angle in image should roughly match relative bearing
# But we're getting -51.8 from pixel calculation

# What is the pixel distance from center?
dx = x - FRAME_W/2
dy = y - FRAME_H/2
r_pixel = np.sqrt(dx**2 + dy**2)
diag_half = np.sqrt(FRAME_W**2 + FRAME_H**2) / 2
print(f"Pixel distance from center: {r_pixel:.0f}")
print(f"Half diagonal: {diag_half:.0f}")
print(f"Normalized radius: {r_pixel/diag_half:.3f}")

# What total angle does the current method give?
radius_norm = r_pixel / diag_half
total_angle = radius_norm * (Z_FOV_DEG / 2.0)
print(f"Total angle (current method): {total_angle:.1f} degrees")

# For an equidistant fisheye, angle = r * (FOV/2) / (image_radius)
# But maybe the lens is NOT equidistant?
# Let's see what happens if we use a smaller effective FOV
for test_fov in [90, 100, 110, 123.6]:
    test_total = radius_norm * (test_fov / 2.0)
    test_phi = np.arctan2(dy, dx)
    test_pan = np.degrees(np.arctan(np.cos(test_phi) * np.tan(np.radians(test_total))))
    print(f"FOV={test_fov}: total_angle={test_total:.1f}, pan={test_pan:.1f}")

# Check multiple detections to see if ANY match expected target directions
print("\n\n=== CHECKING ALL DETECTIONS ===")
all_dets = json.load(open("refined_detections.json"))["detections"]
vec_data = json.load(open("vectors.json"))

for i, det_frame in enumerate(all_dets[:10]):  # Check first 10
    frame_num = det_frame["frame_number"]
    closest = min(telem, key=lambda t: abs(t["frame_number"] - frame_num))
    heading = closest['heading']
    drone_lat = closest['latitude']
    drone_lon = closest['longitude']

    for det in det_frame["detections"]:
        px, py = det["center_x"], det["center_y"]
        p, t = get_angle_from_pixel(px, py)

        # Get vector bearing
        vec_key = str(i)
        if vec_key in vec_data:
            v = vec_data[vec_key]
            vb = np.degrees(np.arctan2(v['vector_y'], v['vector_x'])) % 360
            rel = (vb - heading) % 360
            if rel > 180:
                rel -= 360
        else:
            vb, rel = 0, 0

        # Calculate expected direction to nearest target
        min_dist = float('inf')
        nearest_target = None
        nearest_bearing = 0
        for name, (t_lat, t_lon) in targets.items():
            dlat = t_lat - drone_lat
            dlon = t_lon - drone_lon
            dx_m = dlon * 111000 * np.cos(np.radians(drone_lat))
            dy_m = dlat * 111000
            dist = np.sqrt(dx_m**2 + dy_m**2)
            if dist < min_dist:
                min_dist = dist
                nearest_target = name
                nearest_bearing = np.degrees(np.arctan2(dx_m, dy_m)) % 360

        target_rel = (nearest_bearing - heading) % 360
        if target_rel > 180:
            target_rel -= 360

        print(
            f"Frame {frame_num}: px=({px},{py}), pan={p:.1f}, vec_rel={rel:.1f}, "
            f"target_rel({nearest_target})={target_rel:.1f}, diff={rel - target_rel:.1f}"
        )

# Try using direct spherical coordinates instead of decomposed pan/tilt
print("\n\n=== TESTING DIRECT SPHERICAL APPROACH ===")
# For first detection
det = json.load(open("refined_detections.json"))["detections"][0]
x, y = det["detections"][0]["center_x"], det["detections"][0]["center_y"]
closest = min(telem, key=lambda t: abs(t["frame_number"] - det["frame_number"]))
heading = closest['heading']

dx = x - FRAME_W/2
dy = y - FRAME_H/2
r_pixel = np.sqrt(dx**2 + dy**2)
diag_half = np.sqrt(FRAME_W**2 + FRAME_H**2) / 2

# Total angle from optical axis
total_angle_deg = (r_pixel / diag_half) * (Z_FOV_DEG / 2.0)
total_angle_rad = np.radians(total_angle_deg)

# Direction in image plane (from center, where +X is right, +Y is down in image)
phi_image = np.arctan2(dy, dx)  # Angle in image plane

print(f"Detection: dx={dx:.0f}, dy={dy:.0f}")
print(f"Total angle from center: {total_angle_deg:.1f}°")
print(f"Direction in image (phi): {np.degrees(phi_image):.1f}° (0=right, 90=down, 180=left, -90=up)")

# Convert to camera frame unit vector
# In camera frame: X=right, Y=down, Z=out of lens
# The detection direction in image maps to angles from the optical axis
cam_vec = np.array([
    np.sin(total_angle_rad) * np.cos(phi_image),  # X component (right/left in image)
    np.sin(total_angle_rad) * np.sin(phi_image),  # Y component (down/up in image)  
    np.cos(total_angle_rad)                        # Z component (forward/out of lens)
])
print(f"Camera vector: {cam_vec}")

# Mount transform: 180° rotation around Z
# cam X -> body -X, cam Y -> body -Y, cam Z -> body +Z
body_vec = np.array([-cam_vec[0], -cam_vec[1], cam_vec[2]])
print(f"Body vector: {body_vec}")

# Heading rotation
heading_rad = np.radians(heading)
cos_h, sin_h = np.cos(heading_rad), np.sin(heading_rad)
world_vec = np.array([
    cos_h * body_vec[0] - sin_h * body_vec[1],
    sin_h * body_vec[0] + cos_h * body_vec[1],
    body_vec[2]
])
print(f"World vector: {world_vec}")

world_bearing_direct = np.degrees(np.arctan2(world_vec[1], world_vec[0])) % 360
relative_direct = (world_bearing_direct - heading) % 360
if relative_direct > 180:
    relative_direct -= 360

print(f"World bearing (direct): {world_bearing_direct:.1f}°")
print(f"Relative to heading: {relative_direct:.1f}°")
print("Expected relative to T2: -8.2°")
