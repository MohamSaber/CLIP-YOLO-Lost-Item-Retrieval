"""
YOLO Object Detection Module
Handles object detection using YOLOv8
"""
import torch
import numpy as np
from typing import List, Dict, Tuple
from ultralytics import YOLO
from tqdm import tqdm
import config
from utils import crop_object


class YOLODetector:
    """
    YOLOv8-based object detector
    """
    
    def __init__(self, model_name: str = config.YOLO_MODEL):
     
        print(f"🔍 Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        self.model.to(config.DEVICE)
        print(f"✅ YOLO model loaded on {config.DEVICE}")
        
    def detect_objects(self, frames: List[np.ndarray], 
                       batch_size: int = config.YOLO_BATCH_SIZE) -> List[Dict]:
        """
        Detect objects in frames
        
        example output:
        { # Frame 0
            'boxes': [[120,50,250,400], [300,80,420,380]],
            'classes': ['person', 'person'],
            'confidences': [0.92, 0.87],
            'crops': [image1, image2]
        }
        """
        all_detections = []
        
        print(f"🔍 Detecting objects in {len(frames)} frames...")
        
        # Process frames in batches
        for i in tqdm(range(0, len(frames), batch_size), desc="Detecting objects"):
            batch = frames[i:i + batch_size]
            
            # Run YOLO detection
            results = self.model.predict(
                batch,
                conf=config.YOLO_CONFIDENCE,
                iou=config.YOLO_IOU,
                device=config.DEVICE,
                verbose=False
            )
            
            # Process each result
            for result in results:
                detections = {
                    'boxes': [],
                    'classes': [],
                    'confidences': [],
                    'crops': []
                }
                
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    
                    # Get original frame for cropping
                    frame_idx = len(all_detections)
                    if frame_idx < len(frames):
                        frame = frames[frame_idx]
                        
                        for box, cls, conf in zip(boxes, classes, confidences):
                            detections['boxes'].append(box.tolist())
                            detections['classes'].append(self.model.names[int(cls)])
                            detections['confidences'].append(float(conf))
                            
                            # Crop detected object
                            crop = crop_object(frame, box)
                            detections['crops'].append(crop)
                
                all_detections.append(detections)
        
        total_objects = sum(len(d['boxes']) for d in all_detections)
        print(f"✅ Detected {total_objects} objects across {len(frames)} frames")
        
        return all_detections
    
    def get_class_names(self) -> Dict[int, str]: # -> Dict[int, str]: return type pf the function 
        """
        Get YOLO class names
        
        Returns:
            Dictionary mapping class IDs to names
        """
        return self.model.names