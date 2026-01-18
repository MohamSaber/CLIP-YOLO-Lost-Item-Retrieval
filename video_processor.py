"""
Video Processing Module
Handles video loading and frame extraction
"""
import cv2
import numpy as np
from typing import List, Tuple
from tqdm import tqdm
import config
from utils import resize_frame


class VideoProcessor:
    """
    Processes videos and extracts frames at specified intervals
    """
    
    def __init__(self, fps: int = config.FRAME_EXTRACTION_FPS):
        """
        Initialize VideoProcessor
        
        Args:
            fps: Frames per second to extract
        """
        self.fps = fps
        self.frames = []
        self.timestamps = []
        
    def extract_frames(self, video_path: str) -> Tuple[List[np.ndarray], List[float]]:
      
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if video_fps <= 0:
            raise ValueError("Invalid video FPS")
        
        # Calculate frame interval
        frame_interval = int(video_fps / self.fps)
        if frame_interval < 1:
            frame_interval = 1
        
        frames = []
        timestamps = []
        frame_idx = 0
        
        print(f"📹 Extracting frames from video (FPS: {video_fps:.2f})...")
        
        with tqdm(total=total_frames // frame_interval, desc="Extracting frames") as pbar:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Extract frame at interval
                if frame_idx % frame_interval == 0:
                    # Resize frame for efficiency
                    resized_frame = resize_frame(frame, config.VIDEO_RESIZE_WIDTH)
                    
                    # Convert BGR to RGB
                    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                    
                    frames.append(rgb_frame)
                    timestamp = frame_idx / video_fps
                    timestamps.append(timestamp)
                    
                    pbar.update(1)
                
                frame_idx += 1
        
        cap.release()
        
        self.frames = frames
        self.timestamps = timestamps
        
        print(f"✅ Extracted {len(frames)} frames")
        
        return frames, timestamps
    
    def get_frame_at_timestamp(self, video_path: str, timestamp: float) -> np.ndarray:
      
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(timestamp * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        
        cap.release()
        
        if not ret:
            raise ValueError(f"Cannot read frame at timestamp {timestamp}")
        
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    