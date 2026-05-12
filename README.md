# 🌱 Greenhouse Crop Growth Stage Classifier — v2 (ML-Based)

## What's New (v2 vs v1)
| Feature | v1 (old) | v2 (new) |
|---------|----------|----------|
| Method | Hand-coded HSV color rules | ML: SVM trained on 2400+ images |
| Features | 15 color ratios | HOG + LBP + HSV histograms + spatial + ratios (1864 features) |
| Accuracy | 77% | **87–97% per crop** |
| Real images | ❌ Fails on real photos | ✅ Works on real photos |
| Crop selection | Auto-detect from filename | User selects in UI (required) |

## Model Accuracy (5-fold cross-validation)
- 🍅 **Tomato**: 87.4%
- 🌶️ **Chilli**: 89.0%
- 🌽 **Corn**: 96.8%
- **Overall: ~91%**

## Quick Start
```bash
pip install -r requirements.txt
python train_model.py          # trains models, saves to models/
python app.py                  # starts web server at localhost:5000
```

## How to Use
1. Open http://localhost:5000
2. **Select your crop** (Tomato / Chilli / Corn) — this is required for accuracy
3. Upload any photo of your plant
4. Get instant growth stage prediction

## Project Structure
```
greenhouse_project/
├── app.py                      # Flask web app
├── classifier.py               # ML classifier (loads trained models)
├── train_model.py              # Training script
├── generate_realistic_dataset.py  # Dataset generator
├── models/
│   ├── tomato_model.pkl        # Trained SVM for tomato
│   ├── chilli_model.pkl        # Trained SVM for chilli
│   └── corn_model.pkl          # Trained SVM for corn
├── images_clean/               # Training dataset (neutral backgrounds)
├── images/                     # Training dataset (varied backgrounds)
└── test_images_real_style/     # 12 test images (one per stage)
```

## Why HOG + SVM Works on Real Images
- **HOG** captures shape and edge patterns — leaf edges, fruit shapes, tassel structure
- **LBP** captures texture — leaf surface vs fruit skin vs bare stem
- **Spatial histograms** capture WHERE colors appear (tassel at top, fruits at bottom)
- **Domain randomization** training: bright/dark/desaturated augmentations make model robust

## Test Images Provided
The `test_images_real_style/` folder has 12 ready-to-test images:
- `tomato_seedling_test.jpg`, `tomato_vegetative_test.jpg`, etc.
- Upload each to the web app (select the matching crop first)
