# Streamlit Cloud Deployment Guide

This guide helps you deploy your YOLO object detection app to Streamlit Cloud using GitHub.

## Prerequisites

- GitHub account
- Streamlit Cloud account (free at https://streamlit.io/cloud)
- Trained model file (`runs/train/yolo_detection/weights/best.pt`)

## Step 1: Prepare Your Project

### 1.1 Ensure Model File Exists

Make sure your trained model file exists:
```
runs/train/yolo_detection/weights/best.pt
```

If you trained the model, this file should already exist.

### 1.2 Update .gitignore

The `.gitignore` file is already created and excludes:
- `datasets/` (training data)
- `runs/` (training outputs except model weights)
- `__pycache__/` (Python cache)
- Virtual environments

**Important**: The model weights file is NOT excluded by default. If you want to include it in GitHub, keep it. If it's too large, you may need to use GitHub LFS or host it elsewhere.

### 1.3 Verify Files

Ensure these files exist in your project:
- `app.py` (Streamlit app)
- `requirements.txt` (dependencies including streamlit)
- `runs/train/yolo_detection/weights/best.pt` (trained model)

## Step 2: Create GitHub Repository

### 2.1 Initialize Git

Open terminal in your project directory:

```bash
cd "c:/Users/Maki/Detecting Objects"
git init
```

### 2.2 Add Files to Git

```bash
git add .
```

### 2.3 Commit Changes

```bash
git commit -m "Initial commit: YOLO object detection app"
```

### 2.4 Create GitHub Repository

1. Go to https://github.com/new
2. Create a new repository (name it something like "yolo-object-detection")
3. Don't initialize with README (you already have one)
4. Click "Create repository"

### 2.5 Push to GitHub

```bash
git remote add origin https://github.com/YOUR_USERNAME/yolo-object-detection.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual GitHub username.

## Step 3: Deploy to Streamlit Cloud

### 3.1 Sign Up/Log In to Streamlit Cloud

Go to https://share.streamlit.io and sign up or log in.

### 3.2 Connect GitHub

1. Click "New app"
2. Authorize Streamlit to access your GitHub account
3. Select your repository from the list
4. Select the `main` branch
5. Ensure `app.py` is selected as the main file path

### 3.3 Configure App Settings

- **Repository**: Your repository name
- **Branch**: `main`
- **Main file path**: `app.py`
- **Python version**: 3.10 or 3.11 (recommended)

### 3.4 Advanced Settings (Optional)

If you need to specify environment variables or other settings, click "Advanced settings".

### 3.5 Deploy

Click "Deploy" and wait for the deployment to complete.

## Step 4: Troubleshooting

### Issue: Model file too large for GitHub

If your model file is too large (>100MB), you have options:

**Option A: Use GitHub LFS (Large File Storage)**
```bash
git lfs install
git lfs track "*.pt"
git add .gitattributes
git add runs/train/yolo_detection/weights/best.pt
git commit -m "Add model with LFS"
git push
```

**Option B: Host model elsewhere**
- Upload model to Google Drive, Dropbox, or a cloud storage service
- Get a shareable download link
- Modify `app.py` to download the model on startup

**Option C: Use a smaller model**
- Train with `yolov8n.pt` (nano) instead of larger variants
- The model is already small (~6MB) so this shouldn't be an issue

### Issue: Deployment fails

Check the deployment logs in Streamlit Cloud for specific errors. Common issues:

- Missing dependencies: Ensure `requirements.txt` is complete
- Model file not found: Ensure the model path in `app.py` is correct
- Python version incompatibility: Try different Python versions in Streamlit settings

### Issue: App runs locally but not on Streamlit Cloud

- Check that all file paths are relative (not absolute)
- Ensure the model file is included in the repository
- Verify all dependencies are in `requirements.txt`

## Step 5: Access Your App

Once deployed successfully:
1. Streamlit Cloud will provide a URL (e.g., `https://your-app-name.streamlit.app`)
2. Share this URL with others
3. The app will be publicly accessible

## Step 6: Update Your App

To make changes:
1. Make changes locally
2. Commit and push to GitHub:
   ```bash
   git add .
   git commit -m "Update app"
   git push
   ```
3. Streamlit Cloud will automatically redeploy when it detects changes

## Alternative: Run Locally with Streamlit

If you want to test the Streamlit app locally before deploying:

```bash
streamlit run app.py
```

This will start a local server at `http://localhost:8501`

## Project Structure for Deployment

```
yolo-object-detection/
├── app.py                      # Streamlit app (REQUIRED)
├── requirements.txt             # Dependencies (REQUIRED)
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore rules
├── runs/
│   └── train/
│       └── yolo_detection/
│           └── weights/
│               └── best.pt     # Trained model (REQUIRED)
├── train_model.py              # Training script
├── test_model.py               # Testing script
├── webcam_detection.py         # Webcam detection
├── COMPARATIVE_ANALYSIS.md     # Analysis answers
└── DATASET_GUIDE.md            # Dataset guide
```

## Notes

- The model file is ~6MB, which is well within GitHub's limits
- Streamlit Cloud free tier includes:
  - Community support
  - Unlimited public apps
  - 30-day app inactivity limit (apps sleep after 30 days of inactivity)
- For production use, consider upgrading to Streamlit Cloud paid tier

## Support

- Streamlit Cloud documentation: https://docs.streamlit.io/streamlit-cloud
- GitHub documentation: https://docs.github.com
- Ultralytics YOLO documentation: https://docs.ultralytics.com/

---

**God Bless! rgj**
