"""
YOLO Real-time Object Detection using Webcam
This script performs real-time object detection using a webcam.
"""

from ultralytics import YOLO
import cv2
import time

def webcam_detection(model_path, conf_threshold=0.25):
    """
    Perform real-time object detection using webcam.
    
    Args:
        model_path: Path to the trained model (.pt file)
        conf_threshold: Confidence threshold for detections
    """
    
    # Load the trained model
    print(f"Loading trained model: {model_path}")
    model = YOLO(model_path)
    
    # Initialize webcam
    print("Initializing webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Webcam initialized successfully")
    print("Press 'q' to quit")
    
    # Set frame rate
    fps = 0
    prev_time = time.time()
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Run inference
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # Draw bounding boxes and labels on frame
        annotated_frame = results[0].plot()
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        # Display FPS on frame
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow('YOLO Object Detection', annotated_frame)
        
        # Break loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam detection stopped")

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = 'runs/train/yolo_detection/weights/best.pt'  # Path to trained model
    CONF_THRESHOLD = 0.25  # Confidence threshold
    
    # Start webcam detection
    webcam_detection(
        model_path=MODEL_PATH,
        conf_threshold=CONF_THRESHOLD
    )
