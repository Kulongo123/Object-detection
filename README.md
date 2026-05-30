# YOLO Object Detection Project

This project implements object detection using YOLO (You Only Look Once) algorithm for detecting objects in images and videos.

## Project Overview

This project demonstrates:
- Training a YOLO model on a pre-annotated dataset
- Testing the model on unseen images
- Real-time object detection using webcam
- Performance metrics analysis (Precision, Recall, mAP)

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended for faster training)
- Dependencies listed in `requirements.txt`

## Installation

1. **Clone or download this project**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download a dataset**:
   - See `DATASET_GUIDE.md` for recommended datasets
   - Download from Roboflow Universe or Kaggle
   - Extract to `data/` folder

4. **Verify dataset structure**:
   ```bash
   python setup_dataset.py
   ```

## Dataset Selection

Choose one of the following datasets (see `DATASET_GUIDE.md` for details):

- **Fish Detection**: Aquarium/fish detection
- **Fruit Detection**: Multi-class fruit detection
- **Vehicle Detection**: Traffic monitoring
- **Safety Helmet Detection**: Construction safety

## Usage

### 1. Train the Model

Update the `DATA_YAML` path in `train_model.py` to point to your dataset's `data.yaml` file.

```bash
python train_model.py
```

**Training Parameters** (adjust in `train_model.py`):
- `MODEL_SIZE`: yolov8n.pt (nano), yolov8s.pt (small), yolov8m.pt (medium)
- `EPOCHS`: Number of training epochs (default: 50)
- `BATCH_SIZE`: Batch size (default: 16)

**Training Outputs**:
- Model saved to: `runs/train/yolo_detection/weights/best.pt`
- Training plots: `runs/train/yolo_detection/`
- Metrics logged automatically

### 2. Test the Model

Update the paths in `test_model.py`:
- `MODEL_PATH`: Path to trained model
- `TEST_IMAGES_DIR`: Directory with test images

```bash
python test_model.py
```

**Testing Outputs**:
- Detection results saved to: `runs/detect/test_results/`
- Bounding boxes, class labels, and confidence scores displayed

### 3. Real-time Webcam Detection

```bash
python webcam_detection.py
```

Press 'q' to quit the webcam view.

## Project Structure

```
Detecting Objects/
├── requirements.txt              # Python dependencies
├── train_model.py               # Training script
├── test_model.py                # Testing script
├── webcam_detection.py          # Real-time detection
├── setup_dataset.py             # Dataset verification
├── DATASET_GUIDE.md             # Dataset selection guide
├── README.md                    # This file
├── data/                        # Dataset folder (you create this)
│   ├── train/
│   ├── val/
│   ├── test/
│   └── data.yaml
└── runs/                        # Training/testing outputs (auto-generated)
    ├── train/
    └── detect/
```

## Performance Metrics

The training process records:
- **Training Loss**: Error during training
- **Validation Loss**: Error on validation set
- **Precision**: Accuracy of positive predictions
- **Recall**: Ability to find all positive samples
- **mAP (Mean Average Precision)**: Overall detection performance

## Comparative Analysis Questions

After training and testing, answer these questions:

1. **What is object detection?**
   - Object detection is a computer vision task that identifies and locates objects within images or videos using bounding boxes and class labels.

2. **How does YOLO perform object detection?**
   - YOLO processes the entire image in a single pass, predicting bounding boxes and class probabilities simultaneously using a neural network.

3. **What is the role of a pre-annotated dataset?**
   - Pre-annotated datasets provide labeled images with bounding boxes, eliminating the need for manual annotation and allowing focus on model training.

4. **What do Precision, Recall, and mAP measure?**
   - Precision: Proportion of correct positive predictions
   - Recall: Proportion of actual positives correctly identified
   - mAP: Mean Average Precision across all classes and confidence thresholds

5. **What challenges did you encounter during training?**
   - [Document your specific challenges here]

6. **How can object detection performance be improved?**
   - Increase dataset size and diversity
   - Use data augmentation
   - Fine-tune hyperparameters
   - Use larger model architectures
   - Improve annotation quality

## Submission Requirements

For your assignment submission, include:

- ✅ Source code (all Python files)
- ✅ Screenshots of training results (from `runs/train/`)
- ✅ Screenshots of detection outputs (from `runs/detect/`)
- ✅ Recorded performance metrics (Precision, Recall, mAP)
- ✅ Short discussion/analysis of results
- ✅ Copy of the dataset link used

## Troubleshooting

**CUDA out of memory**: Reduce batch size or use smaller model (yolov8n.pt)

**Dataset not found**: Ensure dataset is in `data/` folder with correct structure

**Poor detection accuracy**: Increase training epochs, use larger dataset, or try larger model

## References

- YOLO Documentation: https://docs.ultralytics.com/
- Roboflow Universe: https://universe.roboflow.com/
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics

## License

This project is for educational purposes.

---

**God Bless! rgj**
