"""
Main Streamlit Application
AI-Powered Lost & Found System Using Intelligent Video Search
"""
import streamlit as st
import numpy as np
import tempfile
import os

import cv2

# Import custom modules
from video_processor import VideoProcessor
from yolo_detector import YOLODetector
from clip_encoder import CLIPEncoder
from similarity_engine import SimilarityEngine
import config
from utils import format_timestamp, draw_bounding_box


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="AI Lost & Found System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-card {
        border: 2px solid #E0E0E0;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        background-color: #FAFAFA;
    }
    .metric-card {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 5px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
def init_session_state():
    """Initialize session state variables"""
    if 'video_processed' not in st.session_state:
        st.session_state.video_processed = False
    if 'video_path' not in st.session_state:
        st.session_state.video_path = None
    if 'search_engine' not in st.session_state:
        st.session_state.search_engine = None
    if 'clip_encoder' not in st.session_state:
        st.session_state.clip_encoder = None
    if 'frames' not in st.session_state:
        st.session_state.frames = None
    if 'timestamps' not in st.session_state:
        st.session_state.timestamps = None


init_session_state()


# ============================================================
# MAIN APPLICATION
# ============================================================
def main():
    """Main application logic"""
    
    # Header
    st.markdown('<div class="main-header">🔍 AI-Powered Lost & Found System</div>', 
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Intelligent Video Search Using YOLOv8 + OpenCLIP + FAISS</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ System Configuration")
        st.info(f"**Device:** {config.DEVICE}")
        st.info(f"**YOLO Model:** {config.YOLO_MODEL}")
        st.info(f"**CLIP Model:** {config.CLIP_MODEL}")
        st.info(f"**Frame Extraction FPS:** {config.FRAME_EXTRACTION_FPS}")
        
        st.markdown("---")
        st.header("📖 How It Works")
        st.markdown("""
        1. **Upload** a surveillance video
        2. **Process** video to extract frames
        3. **Detect** objects using YOLOv8
        4. **Encode** objects with OpenCLIP
        5. **Search** using natural language
        6. **View** matching results with timestamps
        """)
    
    # Main content
    tab1, tab2 = st.tabs(["📹 Video Processing", "🔍 Search Objects"])
    
    # ============================================================
    # TAB 1: VIDEO PROCESSING
    # ============================================================
    with tab1:
        st.header("Step 1: Upload and Process Video")
        
        uploaded_file = st.file_uploader(
            "Upload a video file (MP4, AVI, MOV)",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload surveillance or CCTV footage"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                video_path = tmp_file.name
                st.session_state.video_path = video_path
            
            st.success(f"✅ Video uploaded: {uploaded_file.name}")
            
            # Display video
            st.video(video_path)
            
            # Process button
            if st.button("🚀 Process Video", type="primary", use_container_width=True):
                process_video(video_path)
        
        # Show processing status
        if st.session_state.video_processed:
            st.success("✅ Video processing complete! Go to 'Search Objects' tab.")
            
            # Display statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Frames Extracted", len(st.session_state.frames))
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                total_objects = st.session_state.search_engine.get_total_embeddings()
                st.metric("Objects Detected", total_objects)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                duration = st.session_state.timestamps[-1] if st.session_state.timestamps else 0
                st.metric("Video Duration", f"{duration:.1f}s")
                st.markdown('</div>', unsafe_allow_html=True)
    
    # ============================================================
    # TAB 2: SEARCH
    # ============================================================
    with tab2:
        st.header("Step 2: Search for Lost Items")
        
        if not st.session_state.video_processed:
            st.warning("⚠️ Please upload and process a video first!")
            return
        
        # Search input
        search_query = st.text_input(
            "🔎 Describe the lost item:",
            placeholder="e.g., black backpack, red umbrella, blue jacket...",
            help="Enter a natural language description of what you're looking for"
        )
        
        # Search parameters
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Number of results", 1, 20, config.TOP_K_RESULTS)
        with col2:
            min_similarity = st.slider("Minimum similarity", 0.0, 1.0, 0.0, 0.05)
        
        # Search button
        if st.button("🔍 Search", type="primary", use_container_width=True):
            if not search_query.strip():
                st.error("Please enter a search query!")
            else:
                search_objects(search_query, top_k, min_similarity)


def process_video(video_path: str):
    """
    Process uploaded video through the entire pipeline
    
    Args:
        video_path: Path to the video file
    """
    try:
        with st.spinner("Processing video... This may take a few minutes."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Step 1: Extract frames
            status_text.text("📹 Extracting frames from video...")
            progress_bar.progress(10)
            
            video_processor = VideoProcessor(fps=config.FRAME_EXTRACTION_FPS)
            frames, timestamps = video_processor.extract_frames(video_path)
            
            st.session_state.frames = frames
            st.session_state.timestamps = timestamps
            
            progress_bar.progress(30)
            
            # Step 2: Detect objects
            status_text.text("🔍 Detecting objects with YOLOv8...")
            
            detector = YOLODetector(config.YOLO_MODEL)
            detections = detector.detect_objects(frames)
            
            progress_bar.progress(60)
            
            # Step 3: Encode objects
            status_text.text("🎨 Encoding objects with OpenCLIP...")
            
            encoder = CLIPEncoder(config.CLIP_MODEL, config.CLIP_PRETRAINED)
            st.session_state.clip_encoder = encoder
            
            # Collect all detected object crops
            all_crops = []
            all_metadata = []
            
            for frame_idx, detection in enumerate(detections):
                for crop_idx, crop in enumerate(detection['crops']):
                    all_crops.append(crop)
                    all_metadata.append({
                        'frame_idx': frame_idx,
                        'timestamp': timestamps[frame_idx],
                        'class': detection['classes'][crop_idx],
                        'confidence': detection['confidences'][crop_idx],
                        'bbox': detection['boxes'][crop_idx]
                    })
            
            if len(all_crops) == 0:
                st.error("❌ No objects detected in the video!")
                return
            
            # Encode crops
            embeddings = encoder.encode_images(all_crops)
            
            progress_bar.progress(80)
            
            # Step 4: Build FAISS index
            status_text.text("🔎 Building similarity search index...")
            
            search_engine = SimilarityEngine(dimension=encoder.get_embedding_dimension())
            search_engine.add_embeddings(embeddings, all_metadata)
            
            st.session_state.search_engine = search_engine
            
            progress_bar.progress(100)
            status_text.text("✅ Processing complete!")
            
            st.session_state.video_processed = True
            st.balloons()
    
    except Exception as e:
        st.error(f"❌ Error processing video: {str(e)}")
        st.exception(e)


def search_objects(query: str, top_k: int, min_similarity: float):
    """
    Search for objects matching the text query
    
    Args:
        query: Text search query
        top_k: Number of top results to return
        min_similarity: Minimum similarity threshold
    """
    try:
        with st.spinner("Searching..."):
            # Encode query
            encoder = st.session_state.clip_encoder
            query_embedding = encoder.encode_text(query)
            
            # Search
            search_engine = st.session_state.search_engine
            similarities, indices = search_engine.search(query_embedding, top_k)
            
            # Get metadata
            results = search_engine.get_metadata(indices)
            
            # Filter by minimum similarity
            filtered_results = []
            for i, (similarity, metadata) in enumerate(zip(similarities[0], results)):
                if similarity >= min_similarity:
                    metadata['similarity'] = float(similarity)
                    filtered_results.append(metadata)
            
            # Display results
            st.subheader(f"🎯 Found {len(filtered_results)} matches for: '{query}'")
            
            if len(filtered_results) == 0:
                st.warning("No matches found. Try adjusting the similarity threshold or search query.")
                return
            
            # Display results in grid
            for i, result in enumerate(filtered_results):
                with st.container():
                    st.markdown(f'<div class="result-card">', unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        # Get frame and draw bounding box
                        frame_idx = result['frame_idx']
                        frame = st.session_state.frames[frame_idx].copy()
                        
                        # Draw bounding box
                        frame_with_box = draw_bounding_box(
                            frame,
                            result['bbox'],
                            result['class'],
                            result['confidence']
                        )
                        
                        st.image(frame_with_box, caption=f"Match {i+1}", use_container_width=True)
                    
                    with col2:
                        st.markdown(f"### Match #{i+1}")
                        st.markdown(f"**Similarity Score:** {result['similarity']:.4f}")
                        st.markdown(f"**Detected Class:** {result['class']}")
                        st.markdown(f"**Confidence:** {result['confidence']:.2f}")
                        st.markdown(f"**Timestamp:** {format_timestamp(result['timestamp'])}")
                        st.markdown(f"**Frame Index:** {result['frame_idx']}")
                        
                    
                    
                    st.markdown('</div>', unsafe_allow_html=True)
    
    except Exception as e:
        st.error(f"❌ Search error: {str(e)}")
        st.exception(e)





# ============================================================
# RUN APPLICATION
# ============================================================
if __name__ == "__main__":
    main()