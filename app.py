"""
YOLO Object Detection Streamlit App
Upload an image and detect objects using the trained YOLO model.
"""

import streamlit as st
import numpy as np
from PIL import Image
import os

# Import these after streamlit to avoid conflicts
try:
    from ultralytics import YOLO
    import cv2
except ImportError as e:
    st.error(f"Error importing dependencies: {e}")
    st.info("Please ensure all dependencies are installed correctly.")

# Page configuration
st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🔍",
    layout="wide"
)

# Title and description
st.title("🔍 YOLO Object Detection")
st.markdown("""
Upload an image to detect objects using the trained YOLOv8 model.
The model will detect objects and display bounding boxes with class labels and confidence scores.
""")

# Sidebar
st.sidebar.header("Settings")

# Model path
MODEL_PATH = 'runs/train/yolo_detection/weights/best.pt'

# Confidence threshold
conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)

# IOU threshold
iou_threshold = st.sidebar.slider(
    "IOU Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.45,
    step=0.05
)

# Load model
@st.cache_resource
def load_model(model_path):
    """Load the YOLO model with caching."""
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Check if model exists
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at {MODEL_PATH}")
    st.info("Please train the model first by running: python train_model.py")
    st.stop()

# Load the model
model = load_model(MODEL_PATH)

if model is None:
    st.error("Failed to load the model.")
    st.stop()

st.sidebar.success("Model loaded successfully!")

# File upload
st.header("Upload Image")
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=['jpg', 'jpeg', 'png', 'bmp']
)

if uploaded_file is not None:
    # Read the image
    image = Image.open(uploaded_file)
    image_array = np.array(image)
    
    # Display original image
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_column_width=True)
    
    # Run inference
    with st.spinner("Detecting objects..."):
        results = model(image_array, conf=conf_threshold, iou=iou_threshold)
    
    # Get the result with bounding boxes
    result = results[0]
    
    # Draw bounding boxes on the image
    annotated_image = result.plot()
    
    # Convert BGR to RGB for display
    annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
    
    with col2:
        st.subheader("Detected Objects")
        st.image(annotated_image_rgb, use_column_width=True)
    
    # Display detection information
    st.header("Detection Results")
    
    boxes = result.boxes
    num_detections = len(boxes)
    
    st.metric("Number of Objects Detected", num_detections)
    
    if num_detections > 0:
        st.subheader("Detected Objects Details")
        
        # Create a table with detection details
        detection_data = []
        for i, box in enumerate(boxes):
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            detection_data.append({
                "Object": class_name,
                "Confidence": f"{confidence:.2%}",
                "Bounding Box": f"[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]"
            })
        
        st.dataframe(detection_data, use_container_width=True)
        
        # Show class distribution
        st.subheader("Class Distribution")
        class_counts = {}
        for box in boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        if class_counts:
            st.bar_chart(class_counts)
    else:
        st.warning("No objects detected in the image. Try lowering the confidence threshold.")

# Footer
st.markdown("---")
st.markdown("""
**Model Information:**
- Architecture: YOLOv8n (Nano)
- Training Dataset: COCO8 (8 images, 80 classes)
- Training Epochs: 50
- Final mAP50: 0.8885
- Final mAP50-95: 0.6543
- Final Precision: 0.7708
- Final Recall: 0.8333
""")
