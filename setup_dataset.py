"""
Dataset Setup Helper Script
This script helps verify and set up your dataset structure.
"""

import os
import yaml
from pathlib import Path

def verify_dataset_structure(data_path):
    """
    Verify that the dataset has the correct YOLO structure.
    
    Args:
        data_path: Path to the dataset directory
    """
    
    print("="*50)
    print("DATASET STRUCTURE VERIFICATION")
    print("="*50)
    
    # Check if data.yaml exists
    yaml_path = os.path.join(data_path, 'data.yaml')
    if not os.path.exists(yaml_path):
        print(f"❌ ERROR: data.yaml not found at {yaml_path}")
        print("   Please ensure your dataset includes a data.yaml file")
        return False
    
    print(f"✅ Found data.yaml at {yaml_path}")
    
    # Read and display data.yaml contents
    with open(yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print("\nDataset Configuration:")
    print(f"  Path: {data_config.get('path', 'Not specified')}")
    print(f"  Train: {data_config.get('train', 'Not specified')}")
    print(f"  Val: {data_config.get('val', 'Not specified')}")
    print(f"  Test: {data_config.get('test', 'Not specified')}")
    
    if 'names' in data_config:
        print(f"\n  Classes ({len(data_config['names'])}):")
        for idx, name in data_config['names'].items():
            print(f"    {idx}: {name}")
    
    # Check for required directories
    required_dirs = ['train/images', 'train/labels', 'val/images', 'val/labels']
    
    print("\n" + "-"*50)
    print("Checking directory structure:")
    print("-"*50)
    
    all_exist = True
    for dir_path in required_dirs:
        full_path = os.path.join(data_path, dir_path)
        if os.path.exists(full_path):
            # Count files
            image_files = list(Path(full_path).glob('*'))
            print(f"✅ {dir_path}: {len(image_files)} files")
        else:
            print(f"❌ {dir_path}: NOT FOUND")
            all_exist = False
    
    # Check test directory (optional)
    test_dir = os.path.join(data_path, 'test/images')
    if os.path.exists(test_dir):
        test_files = list(Path(test_dir).glob('*'))
        print(f"✅ test/images: {len(test_files)} files (optional)")
    else:
        print(f"⚠️  test/images: NOT FOUND (optional, but recommended)")
    
    print("\n" + "="*50)
    if all_exist:
        print("✅ DATASET STRUCTURE VALID")
        print("="*50)
        return True
    else:
        print("❌ DATASET STRUCTURE INVALID")
        print("="*50)
        print("\nPlease ensure your dataset has the following structure:")
        print("data/")
        print("├── train/")
        print("│   ├── images/")
        print("│   └── labels/")
        print("├── val/")
        print("│   ├── images/")
        print("│   └── labels/")
        print("├── test/ (optional)")
        print("│   ├── images/")
        print("│   └── labels/")
        print("└── data.yaml")
        return False

def create_sample_data_yaml(data_path, class_names):
    """
    Create a sample data.yaml file if one doesn't exist.
    
    Args:
        data_path: Path to the dataset directory
        class_names: List of class names
    """
    
    yaml_content = {
        'path': os.path.abspath(data_path),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(class_names),
        'names': {i: name for i, name in enumerate(class_names)}
    }
    
    yaml_path = os.path.join(data_path, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"✅ Created data.yaml at {yaml_path}")

if __name__ == "__main__":
    # Configuration
    DATA_PATH = 'data'  # Path to your dataset directory
    
    # Verify dataset structure
    if os.path.exists(DATA_PATH):
        verify_dataset_structure(DATA_PATH)
    else:
        print(f"❌ Dataset directory not found: {DATA_PATH}")
        print("Please download a dataset and place it in the 'data' folder")
