"""
YOLO Object Detection Testing Script
This script tests a trained YOLO model on images and displays detection results.
"""

from ultralytics import YOLO
import cv2
import os
from pathlib import Path

def test_yolo_model(model_path, test_images_dir, output_dir='runs/detect'):
    """
    Test a trained YOLO model on test images.
    
    Args:
        model_path: Path to the trained model (.pt file)
        test_images_dir: Directory containing test images
        output_dir: Directory to save detection results
    """
    
    # Load the trained model
    print(f"Loading trained model: {model_path}")
    model = YOLO(model_path)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files from test directory
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    test_images = []
    
    for ext in image_extensions:
        test_images.extend(Path(test_images_dir).glob(f'*{ext}'))
        test_images.extend(Path(test_images_dir).glob(f'*{ext.upper()}'))
    
    if not test_images:
        print(f"No images found in {test_images_dir}")
        return
    
    print(f"Found {len(test_images)} test images")
    
    # Run inference on each image
    results_list = []
    for i, image_path in enumerate(test_images):
        print(f"\nProcessing image {i+1}/{len(test_images)}: {image_path.name}")
        
        # Run inference
        results = model(str(image_path), conf=0.25, iou=0.45)
        results_list.append(results)
        
        # Display detection information
        for result in results:
            boxes = result.boxes
            print(f"  Detected {len(boxes)} objects")
            
            for j, box in enumerate(boxes):
                # Get class name
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                
                # Get confidence score
                confidence = float(box.conf[0])
                
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                print(f"    Object {j+1}: {class_name} (Confidence: {confidence:.2f})")
                print(f"      Bounding Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        
        # Save the result image with bounding boxes
        for result in results:
            annotated_image = result.plot()
            output_path = os.path.join(output_dir, f"detected_{image_path.name}")
            cv2.imwrite(output_path, annotated_image)
            print(f"  Saved detection result to: {output_path}")
    
    print("\n" + "="*50)
    print("TESTING COMPLETED")
    print("="*50)
    print(f"Processed {len(test_images)} images")
    print(f"Results saved to: {output_dir}")
    
    return results_list

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = 'runs/train/yolo_detection/weights/best.pt'  # Path to trained model
    TEST_IMAGES_DIR = 'datasets/coco8/images/val'  # COCO8 validation images (downloads to datasets/)
    OUTPUT_DIR = 'runs/detect/test_results'  # Output directory for results
    
    # Test the model
    results = test_yolo_model(
        model_path=MODEL_PATH,
        test_images_dir=TEST_IMAGES_DIR,
        output_dir=OUTPUT_DIR
    )
