# Utility modules for target detection
from .detection import process_frame, draw_detections, get_params_from_trackbars, create_trackbars
from .video import batch_extract_frames, get_single_frame, get_video_info
from .line import get_line_angle, merge_similar_lines, check_quadrilateral_pattern
from .geo import get_angle_from_pixel, get_vector_for_belly_mount
