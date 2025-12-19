"""
Second pass processing - loads detections from JSON and runs filtering on cropped areas at full resolution
"""
import av
import cv2
import json
import numpy as np

# Load detections from JSON
detections_path = r"C:\Users\koala\PycharmProjects\PythonProject\detections.json"
with open(detections_path, 'r') as f:
    data = json.load(f)

video_path = data['video_path']
all_detections = data['detections']

print(f"Loaded {len(all_detections)} frames with detections from {video_path}")

# Open video
container = av.open(video_path)
# Get video properties
stream = container.streams.video[0]

# Equivalent to cv2.CAP_PROP_FRAME_WIDTH / HEIGHT
width = stream.width
height = stream.height

fps = float(stream.average_rate)

# Equivalent to cv2.CAP_PROP_FRAME_COUNT
# Note: This is an estimate based on container metadata
total_frames = stream.frames
container.close()
print(f"Video: {width}x{height} @ {fps}fps, {total_frames} total frames")


def get_opencv_frame(video_path, target_idx):
    container = av.open(video_path)
    stream = container.streams.video[0]

    # Fast seek using the timestamp logic
    fps = stream.average_rate
    target_timestamp = int(target_idx / fps / stream.time_base)
    container.seek(target_timestamp, stream=stream, backward=True, any_frame=False)

    for decoded_frame in container.decode(video=0):
        current_idx = int(decoded_frame.pts * stream.time_base * fps)
        if current_idx < target_idx:
            continue

        if current_idx == target_idx:
            # --- THE CRITICAL STEP ---
            # Convert PyAV decoded_frame directly to a BGR NumPy array for OpenCV
            cv2_image = decoded_frame.to_ndarray(format='bgr24')

            container.close()
            return cv2_image

    container.close()
    return None
# Create tuning window
cv2.namedWindow('Tuning')
def nothing(x): pass

# Trackbars for filtering
cv2.createTrackbar('BlurSize', 'Tuning', 3, 15, nothing)
cv2.createTrackbar('CannyLow', 'Tuning', 30, 255, nothing)
cv2.createTrackbar('CannyHigh', 'Tuning', 90, 255, nothing)
cv2.createTrackbar('MinArea', 'Tuning', 100, 5000, nothing)
cv2.createTrackbar('MaxArea', 'Tuning', 5000, 20000, nothing)
cv2.createTrackbar('MaxCircularity', 'Tuning', 85, 100, nothing)
cv2.createTrackbar('Padding', 'Tuning', 50, 200, nothing)

# Refined detections storage
refined_detections = []

# Process each frame with detections
for frame_idx, frame_data in enumerate(all_detections):
    frame_number = frame_data['frame_number']
    detections = frame_data['detections']

    # Seek to the frame
    frame = get_opencv_frame(video_path, frame_number)


    frame_refined_detections = []

    # Process each detection in this frame at full resolution
    for i, det in enumerate(detections):
        x, y, w, h = det['x'], det['y'], det['w'], det['h']

        # Get padding from trackbar
        padding = cv2.getTrackbarPos('Padding', 'Tuning')
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)

        # Extract ROI at full resolution
        roi = frame[y1:y2, x1:x2].copy()
        if roi.size == 0:
            continue

        # ====== RUN FILTERING PIPELINE ON ROI ======

        # Convert to grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Gaussian blur
        blur_size = cv2.getTrackbarPos('BlurSize', 'Tuning')
        blur_size = max(3, blur_size if blur_size % 2 != 0 else blur_size + 1)
        blur = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)

        # Canny edge detection
        canny_low = cv2.getTrackbarPos('CannyLow', 'Tuning')
        canny_high = cv2.getTrackbarPos('CannyHigh', 'Tuning')
        edges = cv2.Canny(blur, canny_low, canny_high)

        # Find contours in the ROI
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Get filter values
        min_area = cv2.getTrackbarPos('MinArea', 'Tuning')
        max_area = cv2.getTrackbarPos('MaxArea', 'Tuning')
        max_circularity = cv2.getTrackbarPos('MaxCircularity', 'Tuning') / 100.0

        # Create display images
        roi_display = roi.copy()
        edges_display = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        for cnt in contours:
            area = cv2.contourArea(cnt)

            # Filter by area
            if area < min_area or area > max_area:
                cv2.drawContours(roi_display, [cnt], 0, (0, 0, 255), 1)  # Red - rejected area
                continue

            # Compute convex hull
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue

            # Calculate circularity
            perimeter = cv2.arcLength(hull, True)
            if perimeter == 0:
                continue
            circularity = (4 * np.pi * hull_area) / (perimeter * perimeter)

            # Filter circular blobs
            if circularity > max_circularity:
                cv2.drawContours(roi_display, [hull], 0, (255, 0, 255), 1)  # Magenta - too circular
                continue

            # Passed all filters - draw in green
            cv2.drawContours(roi_display, [hull], 0, (0, 255, 0), 2)
            cv2.drawContours(edges_display, [hull], 0, (0, 255, 0), 2)

            # Get bounding rect in ROI coordinates
            rx, ry, rw, rh = cv2.boundingRect(hull)

            # Convert back to full frame coordinates
            full_x = x1 + rx
            full_y = y1 + ry

            # Store refined detection
            frame_refined_detections.append({
                "x": full_x,
                "y": full_y,
                "w": rw,
                "h": rh,
                "area": int(hull_area),
                "circularity": round(circularity, 3)
            })

            # Draw on ROI
            cv2.putText(roi_display, f"A:{int(hull_area)} C:{circularity:.2f}", (rx, ry - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # Scale up ROI for visibility
        scale = 4
        roi_scaled = cv2.resize(roi_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        edges_scaled = cv2.resize(edges_display, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        gray_scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        blur_scaled = cv2.resize(blur, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

        # Show pipeline steps for this ROI
        cv2.imshow(f'ROI {i+1} - Original', roi_scaled)
        cv2.imshow(f'ROI {i+1} - Grayscale', gray_scaled)
        cv2.imshow(f'ROI {i+1} - Blur', blur_scaled)
        cv2.imshow(f'ROI {i+1} - Edges', edges_scaled)

        # Draw detection box on main frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)  # Cyan - original detection
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)  # Blue - padded ROI area

    # Draw refined detections on main frame
    for rd in frame_refined_detections:
        cv2.rectangle(frame, (rd['x'], rd['y']), (rd['x'] + rd['w'], rd['y'] + rd['h']), (0, 255, 0), 2)

    # Store refined detections for this frame
    if frame_refined_detections:
        refined_detections.append({
            "frame_number": frame_number,
            "detections": frame_refined_detections
        })

    # Add frame info
    cv2.putText(frame, f"Frame: {frame_number} ({frame_idx+1}/{len(all_detections)}) | Original: {len(detections)} | Refined: {len(frame_refined_detections)}",
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show full frame (resized for display)
    frame_display = cv2.resize(frame, (1280, 720))
    cv2.imshow('Full Frame', frame_display)

    # Controls
    key = cv2.waitKey(0) & 0xFF

    if key == ord('q'):
        print("Exiting...")
        break
    elif key == ord('s'):
        # Save refined detections so far
        output_path = r"C:\Users\koala\PycharmProjects\PythonProject\refined_detections.json"
        with open(output_path, 'w') as f:
            json.dump({
                "video_path": video_path,
                "total_frames_with_detections": len(refined_detections),
                "detections": refined_detections
            }, f, indent=2)
        print(f"Saved refined detections to {output_path}")

    # Close ROI windows before next frame
    for i in range(len(detections)):
        cv2.destroyWindow(f'ROI {i+1} - Original')
        cv2.destroyWindow(f'ROI {i+1} - Grayscale')
        cv2.destroyWindow(f'ROI {i+1} - Blur')
        cv2.destroyWindow(f'ROI {i+1} - Edges')

# Save final refined detections
output_path = r"C:\Users\koala\PycharmProjects\PythonProject\refined_detections.json"
with open(output_path, 'w') as f:
    json.dump({
        "video_path": video_path,
        "total_frames_with_detections": len(refined_detections),
        "detections": refined_detections
    }, f, indent=2)
print(f"Refined detections saved to {output_path}")


cv2.destroyAllWindows()
print("Second pass complete!")

