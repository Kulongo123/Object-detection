# Dataset Selection Guide

This guide helps you select and download a pre-annotated dataset for YOLO object detection.

## Recommended Datasets from Roboflow Universe

### Option 1: Fish Detection
- **Dataset**: Fish Detection YOLO Dataset
- **Link**: https://universe.roboflow.com/techtrade-co/fish-detection-yolo-nac9z
- **Classes**: Fish
- **Description**: Good for aquarium/fish detection tasks

### Option 2: Fruit Detection
- **Dataset**: Fruits by YOLO
- **Link**: https://universe.roboflow.com/fruitsdetection/fruits-by-yolo
- **Classes**: Various fruits (apple, banana, orange, etc.)
- **Description**: Multi-class fruit detection with clear visual examples

### Option 3: Vehicle Detection
- **Dataset**: Vehicle Detection with YOLO V11
- **Link**: https://universe.roboflow.com/thilan/vehicle-detection-with-yolo-v11
- **Classes**: Cars, buses, trucks
- **Description**: Traffic monitoring and autonomous vehicle applications

### Option 4: Safety Helmet Detection
- **Dataset**: Search "safety helmet" on Roboflow Universe
- **Classes**: Safety helmets, workers
- **Description**: Construction safety monitoring

## How to Download Dataset from Roboflow

1. **Visit the dataset link** (choose one from above)
2. **Sign up/login** to Roboflow (free account required)
3. **Click "Download Dataset"**
4. **Select export format**: Choose "YOLO v8" or "YOLO v5"
5. **Select download options**:
   - Train/Val/Test split (recommended: 70% train, 20% val, 10% test)
   - Download as ZIP file
6. **Extract the ZIP file** to your project folder

## Expected Dataset Structure

After downloading and extracting, your dataset should have this structure:

```
data/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels/
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
├── val/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

## data.yaml File Format

The `data.yaml` file should contain:

```yaml
path: /path/to/dataset  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images  # val images (relative to 'path')
test: test/images  # test images (optional)

# Classes
names:
  0: class_name_1
  1: class_name_2
  2: class_name_3
  # ... more classes
```

## Alternative: Kaggle Datasets

You can also find datasets on Kaggle:
1. Visit: https://www.kaggle.com/datasets
2. Search for: "YOLO object detection dataset"
3. Popular options:
   - Fish Detection
   - Fruit Detection
   - Vehicle Detection
   - Custom Object Detection

## After Downloading

1. Place the dataset in the `data/` folder
2. Update the `DATA_YAML` path in `train_model.py`
3. Update the `TEST_IMAGES_DIR` path in `test_model.py`
4. Run the training script

## Dataset Requirements for This Project

- ✅ Pre-annotated with bounding boxes
- ✅ YOLO format (TXT labels + data.yaml)
- ✅ Split into train/val/test sets
- ✅ At least 100-500 images for good training
- ✅ Clear class labels
