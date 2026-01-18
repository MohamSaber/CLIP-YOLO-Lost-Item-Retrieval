# AI-Powered Lost and Found System

This project uses CLIP, YOLOv8, and similarity search to detect and match lost items from video streams.

## Features
- Object detection using YOLOv8
- Semantic encoding using CLIP
- Similarity engine for item retrieval
- Video ingestion and processing pipeline

## Folder Structure
- main.py               (entry point)
- clip_encoder.py       (CLIP model encoding)
- similarity_engine.py  (vector similarity)
- video_processor.py    (frame extraction)
- yolo_detector.py      (YOLO inferencing)
- utils.py              (helpers)

## Requirements
Install dependencies using:
pip install -r requirements.txt

## Model Weights
Download YOLOv8 weights from:
https://github.com/ultralytics/ultralytics

## Dataset / Videos
Place sample videos in: `sample_videos/`
(Do not upload videos to GitHub)

## How to Run
python main.py

