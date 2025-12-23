"""
Belly Mount Camera Rotation Test

Mount Configuration:
- Camera lens pointing DOWN at ground
- TOP of camera/image points to RIGHT WING
- RIGHT side of image = TAIL direction

Solution Found: 180° rotation around Z axis
This maps:
- Camera X (right in image) → Body -X (tail)
- Camera Y (down in image, standard coords) → Body -Y (left wing)
  So Camera -Y (up in image) → Body +Y (right wing)
- Camera Z (out of lens) → Body Z (down)
"""

from scipy.spatial.transform import Rotation as R
import numpy as np

# Camera axes
cam_forward = np.array([0, 0, 1])  # Z - out of lens
cam_right = np.array([1, 0, 0])    # X - right in image
cam_up = np.array([0, 1, 0])       # Y - up in image

# The solution: 180° around Z
mount_rotation = R.from_euler('z', 180, degrees=True)

print("=== MOUNT ROTATION SOLUTION ===")
print("Rotation: 180° around Z axis")
print()
print("Camera to Body frame mapping:")
print(f"  Cam Forward [0,0,1] → Body {np.round(mount_rotation.apply(cam_forward), 3)}")
print(f"  Cam Right [1,0,0]   → Body {np.round(mount_rotation.apply(cam_right), 3)}")
print(f"  Cam Up [0,1,0]      → Body {np.round(mount_rotation.apply(cam_up), 3)}")
print()
print("Interpretation:")
print("  - Cam Forward → [0,0,1] = Body Z (down) ✓")
print("  - Cam Right → [-1,0,0] = Body -X (tail) ✓")
print("  - Cam Up → [0,-1,0] = Body -Y (left wing)")
print("    So image TOP (cam -Y) → Body +Y (right wing) ✓")

