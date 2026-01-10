import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. GENERATE A DUMMY IMAGE (A GRID)
# We create a black image with white grid lines so you can see the straight lines.
height, width = 600, 600
image = np.zeros((height, width, 3), dtype=np.uint8)

# Draw a grid
for i in range(0, width, 50):
    cv2.line(image, (i, 0), (i, height), (255, 255, 255), 2) # Vertical lines
    cv2.line(image, (0, i), (width, i), (255, 255, 255), 2) # Horizontal lines

# 2. DEFINE THE POINTS
# Imagine the drone is banked. The camera sees a trapezoid.
# We pick 4 points in the "Image" that represent a square on the "Ground".

# Source Points (The Distorted Trapezoid in the camera view)
# Notice the top is narrower (150 to 450) than the bottom (50 to 550).
# This simulates the "Keystone" effect of looking at an angle.
src_points = np.float32([
    [150, 150],  # Top-Left (Squeezed in)
    [450, 150],  # Top-Right (Squeezed in)
    [50,  500],  # Bottom-Left (Wide)
    [550, 500]   # Bottom-Right (Wide)
])

# Destination Points (The Flat Map)
# We tell the computer: "These 4 points SHOULD form a perfect square."
dst_points = np.float32([
    [0, 0],       # Top-Left
    [600, 0],     # Top-Right
    [0, 600],     # Bottom-Left
    [600, 600]    # Bottom-Right
])

# 3. CALCULATE THE HOMOGRAPHY MATRIX
# The function finds the math needed to transform 'src' to 'dst'
H = cv2.getPerspectiveTransform(src_points, dst_points)

print("The Homography Matrix (3x3):")
print(H)

# 4. APPLY THE STRETCH (WARP)
# Apply the matrix H to the entire image
warped_image = cv2.warpPerspective(image, H, (width, height))

# 5. VISUALIZATION
plt.figure(figsize=(10, 5))

# Show Original (Simulated Banked View)
plt.subplot(1, 2, 1)
plt.title("Banked View (Trapezoid)")
plt.imshow(image)
# Draw the red markers to show the corners we picked
for pt in src_points:
    plt.scatter(pt[0], pt[1], color='red', s=100, marker='x')

# Show Rectified (Top-Down Map)
plt.subplot(1, 2, 2)
plt.title("Rectified View (Top-Down)")
plt.imshow(warped_image)

plt.show()