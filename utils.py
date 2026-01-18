"""
utils contains Helper functions used by other modules
"""
import cv2
import numpy as np
from typing import Tuple, List
from datetime import timedelta


def format_timestamp(seconds: float) -> str:
    """
    Convert seconds to HH:MM:SS format
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted timestamp string
    """
    td = timedelta(seconds=seconds)
    hours = td.seconds // 3600
    minutes = (td.seconds % 3600) // 60
    secs = td.seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def resize_frame(frame: np.ndarray, width: int) -> np.ndarray:
    """
    Resize frame while maintaining aspect ratio
    
    Args:
        frame: Input frame
        width: Target width
        
    Returns:
        Resized frame
    """
    height = int(frame.shape[0] * (width / frame.shape[1]))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def crop_object(frame: np.ndarray, bbox: List[float]) -> np.ndarray:
    """
    Crop object from frame using bounding box
    
    Args:
        frame: Input frame
        bbox: Bounding box [x1, y1, x2, y2]
        
    Returns:
        Cropped object image
    """
    x1, y1, x2, y2 = map(int, bbox)
    # Ensure coordinates are within frame bounds
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    
    cropped = frame[y1:y2, x1:x2]
    
    # Handle edge case of empty crop
    if cropped.size == 0:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    
    return cropped


def draw_bounding_box(frame: np.ndarray, bbox: List[float], 
                      label: str = "", confidence: float = 0.0) -> np.ndarray:
    """
    Draw bounding box and label on frame
    
    Args:
        frame: Input frame
        bbox: Bounding box [x1, y1, x2, y2]
        label: Class label
        confidence: Detection confidence
        
    Returns:
        Frame with bounding box drawn
    """
    frame_copy = frame.copy()
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw rectangle
    cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Draw label
    if label:
        text = f"{label} {confidence:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
        )
        cv2.rectangle(
            frame_copy, 
            (x1, y1 - text_height - 10), 
            (x1 + text_width, y1), 
            (0, 255, 0), 
            -1
        )
        cv2.putText(
            frame_copy, 
            text, 
            (x1, y1 - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            (0, 0, 0), 
            2
        )
    
    return frame_copy


def validate_video_file(file_path: str) -> Tuple[bool, str]:
    """
    Validate video file
    
    Args:
        file_path: Path to video file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return False, "Cannot open video file"
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        
        cap.release()
        
        if fps <= 0 or frame_count <= 0:
            return False, "Invalid video properties"
        
        return True, ""
    
    except Exception as e:
        return False, f"Error validating video: {str(e)}"