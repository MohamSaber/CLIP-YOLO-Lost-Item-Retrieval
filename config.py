"""
Configuration file for Lost & Found AI System
Contains all constants and configuration parameters
"""
import torch

# ============================================================
# DEVICE CONFIGURATION
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {DEVICE}")

# ============================================================
# VIDEO PROCESSING CONFIGURATION
# ============================================================
FRAME_EXTRACTION_FPS = 2  # Extract 2 frames per second
MAX_VIDEO_LENGTH_SECONDS = 600  # Max 10 minutes
VIDEO_RESIZE_WIDTH = 640  # Resize frames for faster processing

# ============================================================
# YOLO CONFIGURATION
# ============================================================
YOLO_MODEL = "yolov8n.pt"  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
YOLO_CONFIDENCE = 0.25  # Minimum confidence threshold
YOLO_IOU = 0.45  # IoU threshold for NMS
YOLO_BATCH_SIZE = 16  # Batch size for detection

# ============================================================
# CLIP CONFIGURATION
# ============================================================
CLIP_MODEL = "ViT-B-32"  # OpenCLIP model architecture
CLIP_PRETRAINED = "openai"  # Pretrained weights

# ============================================================
# FAISS CONFIGURATION
# ============================================================
FAISS_INDEX_TYPE = "Flat"  # Flat for exact search, IVF for approximate
EMBEDDING_DIMENSION = 512  # OpenCLIP ViT-B-32 output dimension

# ============================================================
# SEARCH CONFIGURATION
# ============================================================
TOP_K_RESULTS = 10  # Number of top results to return
SIMILARITY_THRESHOLD = 0.0  # Minimum similarity score (0-1)

# ============================================================
# OUTPUT CONFIGURATION
# ============================================================
THUMBNAIL_SIZE = (224, 224)  # Size for preview thumbnails