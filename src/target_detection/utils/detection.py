"""
Trackbar helpers for interactive tuning windows.
"""

import cv2


def create_trackbars(window_name="Tuning"):
    """Create trackbars for tuning second-pass parameters."""
    def nothing(x):
        pass

    cv2.namedWindow(window_name)
    cv2.createTrackbar("Threshold", window_name, 220, 255, nothing)
    cv2.createTrackbar("KernelSize", window_name, 3, 50, nothing)
    cv2.createTrackbar("Alpha(Boost)", window_name, 4, 10, nothing)
    cv2.createTrackbar("MinArea", window_name, 60, 5000, nothing)
    cv2.createTrackbar("MaxArea", window_name, 2000, 10000, nothing)
    cv2.createTrackbar("OpenKernel", window_name, 2, 10, nothing)
    cv2.createTrackbar("BlurSize", window_name, 3, 15, nothing)
    cv2.createTrackbar("MinExtent", window_name, 40, 100, nothing)
    cv2.createTrackbar("MaxExtent", window_name, 65, 100, nothing)
