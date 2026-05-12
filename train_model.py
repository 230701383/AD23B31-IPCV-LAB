"""
Train ML models for Greenhouse Crop Growth Stage Classifier
============================================================
Generates models/ folder with one trained SVM per crop.

Usage:
    python train_model.py

Requirements:
    pip install -r requirements.txt
    (dataset must be in images/ folder — run generate_realistic_dataset.py first)
"""
import os, pickle, warnings
warnings.filterwarnings('ignore')
import cv2, numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

IMAGES_DIR  = "images_clean"   # neutral-background dataset (best for generalization)
MODELS_DIR  = "models"
IMG_SIZE    = (96, 96)
N_PER_CLASS = 200              # images per class

CROPS = {
    "tomato": ["Seedling", "Vegetative", "Flowering", "Fruiting"],
    "chilli": ["Seedling", "Vegetative", "Flowering", "Fruiting"],
    "corn":   ["Seedling", "Vegetative", "Tasseling", "Harvesting"],
}

def extract_features(img_bgr):
    img  = cv2.resize(img_bgr, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    total = IMG_SIZE[0] * IMG_SIZE[1]

    hog_f = hog(gray, orientations=9, pixels_per_cell=(12,12),
                cells_per_block=(2,2), visualize=False, channel_axis=None)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0,10), density=True)

    h_hist = cv2.calcHist([hsv],[0],None,[16],[0,180]).flatten(); h_hist/=(h_hist.sum()+1e-7)
    s_hist = cv2.calcHist([hsv],[1],None,[8],[0,256]).flatten();  s_hist/=(s_hist.sum()+1e-7)
    v_hist = cv2.calcHist([hsv],[2],None,[8],[0,256]).flatten();  v_hist/=(v_hist.sum()+1e-7)

    zone_feats = []
    h = IMG_SIZE[0]
    for z in range(4):
        zone = hsv[z*h//4:(z+1)*h//4, :]
        zh = cv2.calcHist([zone],[0],None,[8],[0,180]).flatten(); zh/=(zh.sum()+1e-7)
        zs = cv2.calcHist([zone],[1],None,[4],[0,256]).flatten(); zs/=(zs.sum()+1e-7)
        zone_feats.extend([zh, zs])

    def r(lo,hi): return cv2.countNonZero(cv2.inRange(hsv,np.array(lo),np.array(hi)))/total
    ratios = np.array([
        r([25,20,15],[100,255,255]), r([35,60,15],[88,255,170]), r([28,10,80],[70,140,255]),
        r([14,35,45],[40,255,255]),  r([0,45,35],[13,255,255])+r([155,45,35],[180,255,255]),
        r([8,0,150],[55,65,255]),    r([11,30,55],[38,235,255]),
        float(np.mean(hsv[:,:,1]))/255.0, float(np.mean(hsv[:,:,2]))/255.0,
        float(np.std(hsv[:,:,0]))/90.0
    ], dtype=np.float32)

    return np.concatenate([hog_f, lbp_hist, h_hist, s_hist, v_hist, *zone_feats, ratios])

def train_all():
    print("\n🌱 GREENHOUSE ML TRAINER")
    print("  Features : HOG + LBP + HSV Histograms + Spatial Pyramid + Color Ratios")
    print("  Model    : SVM with RBF kernel + StandardScaler\n")

    os.makedirs(MODELS_DIR, exist_ok=True)
    results = {}

    for crop, stages in CROPS.items():
        print(f"  {'='*50}")
        print(f"  Crop: {crop.upper()}")
        print(f"  {'='*50}")
        X, y = [], []
        for li, stage in enumerate(stages):
            folder = os.path.join(IMAGES_DIR, crop, stage.lower())
            if not os.path.exists(folder):
                print(f"  ⚠️  Missing: {folder}"); continue
            files = sorted([f for f in os.listdir(folder) if f.endswith('.jpg')])[:N_PER_CLASS]
            print(f"  Loading {stage}: {len(files)} images", end=" ", flush=True)
            for fn in files:
                img = cv2.imread(os.path.join(folder, fn))
                if img is None: continue
                X.append(extract_features(img)); y.append(li)
            print("✓")

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        print(f"\n  Dataset  : {len(X)} samples × {X.shape[1]} features")

        model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', C=20, gamma='scale',
                        probability=True, random_state=42, cache_size=1000)),
        ])

        print("  Cross-validation (5-fold)...", flush=True)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"  CV Accuracy: {scores.mean()*100:.1f}% ± {scores.std()*100:.1f}%")

        model.fit(X, y)
        train_acc = model.score(X, y)
        print(f"  Train Acc  : {train_acc*100:.1f}%")

        path = os.path.join(MODELS_DIR, f"{crop}_model.pkl")
        with open(path, 'wb') as f:
            pickle.dump({'model': model, 'stages': stages, 'crop': crop,
                         'cv_acc': float(scores.mean()), 'img_size': IMG_SIZE}, f)
        print(f"  💾 Saved   : {path}\n")
        results[crop] = scores.mean()

    print("=" * 52)
    print("  FINAL RESULTS")
    print("=" * 52)
    for crop, acc in results.items():
        bar = "█" * int(acc * 25)
        print(f"  {crop.capitalize():10s}: {acc*100:.1f}%  {bar}")
    overall = sum(results.values()) / len(results)
    print(f"  {'Overall':10s}: {overall*100:.1f}%")
    print("=" * 52)
    print("\n✅ All models saved to models/\n")

if __name__ == "__main__":
    train_all()
