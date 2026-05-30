"""
YOLO Object Detection Training Script
This script trains a YOLO model on a pre-annotated dataset.
"""

from ultralytics import YOLO
import torch
import yaml
import os

def train_yolo_model(data_yaml_path, model_size='yolov8n.pt', epochs=50, batch_size=16):
    """
    Train a YOLO model on the specified dataset.
    
    Args:
        data_yaml_path: Path to the data.yaml configuration file
        model_size: Pretrained model to use (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt)
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load a pretrained YOLO model
    print(f"Loading pretrained model: {model_size}")
    model = YOLO(model_size)
    
    # Train the model
    print(f"Starting training for {epochs} epochs...")
    print(f"Dataset configuration: {data_yaml_path}")
    
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=640,
        device=device,
        project='runs/train',
        name='yolo_detection',
        save=True,
        plots=True,
        verbose=True
    )
    
    # Print training metrics
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Final mAP50: {results.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"Final mAP50-95: {results.results_dict['metrics/mAP50-95(B)']:.4f}")
    print(f"Final Precision: {results.results_dict['metrics/precision(B)']:.4f}")
    print(f"Final Recall: {results.results_dict['metrics/recall(B)']:.4f}")
    
    # Save the trained model
    model_path = 'runs/train/yolo_detection/weights/best.pt'
    print(f"\nBest model saved at: {model_path}")
    
    return model, results

if __name__ == "__main__":
    # Configuration
    DATA_YAML = 'coco8.yaml'  # COCO8 dataset (built-in, downloads automatically)
    MODEL_SIZE = 'yolov8n.pt'     # Options: yolov8n.pt (nano), yolov8s.pt (small), yolov8m.pt (medium)
    EPOCHS = 50
    BATCH_SIZE = 16
    
    # Train the model
    model, results = train_yolo_model(
        data_yaml_path=DATA_YAML,
        model_size=MODEL_SIZE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
