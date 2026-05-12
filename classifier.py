"""
Greenhouse Crop Growth Stage Classifier — ML-Based v2
Uses trained SVM models (HOG + LBP + HSV features).
Run train_model.py first to generate models/ folder.
"""
import os, pickle, warnings
warnings.filterwarnings('ignore')
import cv2, numpy as np
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = (96, 96)
_MODEL_CACHE = {}

CROP_STAGES = {
    "tomato": {
        "stages": ["Seedling","Vegetative","Flowering","Fruiting"],
        "descriptions": {
            "Seedling":   "Young plant, light green, 2-4 small leaves",
            "Vegetative": "Bushy plant with deep dark green foliage",
            "Flowering":  "Green plant with visible yellow flowers",
            "Fruiting":   "Plant bearing red/orange tomato fruits",
        },
        "color": "#e05040", "emoji": "🍅",
    },
    "chilli": {
        "stages": ["Seedling","Vegetative","Flowering","Fruiting"],
        "descriptions": {
            "Seedling":   "Tiny plant with 2-3 narrow leaves",
            "Vegetative": "Tall plant with narrow dark green leaves",
            "Flowering":  "Green plant with small white/cream flowers",
            "Fruiting":   "Plant with elongated red/orange chilli fruits",
        },
        "color": "#f0a030", "emoji": "🌶️",
    },
    "corn": {
        "stages": ["Seedling","Vegetative","Tasseling","Harvesting"],
        "descriptions": {
            "Seedling":   "Short plant with strap-like green leaves",
            "Vegetative": "Tall plant with wide green leaves",
            "Tasseling":  "Mature plant with golden tassel at top",
            "Harvesting": "Plant with golden yellow corn cobs visible",
        },
        "color": "#e3b341", "emoji": "🌽",
    },
}

def load_model(crop):
    if crop in _MODEL_CACHE:
        return _MODEL_CACHE[crop]
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "models", f"{crop}_model.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}\nRun: python train_model.py")
    with open(path, "rb") as f:
        meta = pickle.load(f)
    _MODEL_CACHE[crop] = meta
    return meta

def extract_features(img_bgr):
    img  = cv2.resize(img_bgr, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    total = IMG_SIZE[0] * IMG_SIZE[1]
    hog_f = hog(gray, orientations=9, pixels_per_cell=(12,12), cells_per_block=(2,2), visualize=False, channel_axis=None)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0,10), density=True)
    h_hist = cv2.calcHist([hsv],[0],None,[16],[0,180]).flatten(); h_hist/=(h_hist.sum()+1e-7)
    s_hist = cv2.calcHist([hsv],[1],None,[8],[0,256]).flatten();  s_hist/=(s_hist.sum()+1e-7)
    v_hist = cv2.calcHist([hsv],[2],None,[8],[0,256]).flatten();  v_hist/=(v_hist.sum()+1e-7)
    zone_feats=[]
    for z in range(4):
        h=IMG_SIZE[0]; zone=hsv[z*h//4:(z+1)*h//4,:]
        zh=cv2.calcHist([zone],[0],None,[8],[0,180]).flatten(); zh/=(zh.sum()+1e-7)
        zs=cv2.calcHist([zone],[1],None,[4],[0,256]).flatten(); zs/=(zs.sum()+1e-7)
        zone_feats.extend([zh,zs])
    def r(lo,hi): return cv2.countNonZero(cv2.inRange(hsv,np.array(lo),np.array(hi)))/total
    ratios=np.array([r([25,20,15],[100,255,255]),r([35,60,15],[88,255,170]),r([28,10,80],[70,140,255]),
        r([14,35,45],[40,255,255]),r([0,45,35],[13,255,255])+r([155,45,35],[180,255,255]),
        r([8,0,150],[55,65,255]),r([11,30,55],[38,235,255]),
        float(np.mean(hsv[:,:,1]))/255.0,float(np.mean(hsv[:,:,2]))/255.0,
        float(np.std(hsv[:,:,0]))/90.0],dtype=np.float32)
    return np.concatenate([hog_f,lbp_hist,h_hist,s_hist,v_hist,*zone_feats,ratios])

def _predict(img_bgr, crop):
    meta=load_model(crop); model=meta['model']; stages=meta['stages']
    feat=extract_features(img_bgr).reshape(1,-1)
    pred_idx=int(model.predict(feat)[0])
    proba=model.predict_proba(feat)[0]
    stage=stages[pred_idx]
    crop_info=CROP_STAGES[crop]
    conf={stages[i]:round(float(proba[i]),4) for i in range(len(stages))}
    hsv=cv2.cvtColor(cv2.resize(img_bgr,IMG_SIZE),cv2.COLOR_BGR2HSV)
    total=IMG_SIZE[0]*IMG_SIZE[1]
    def cr(lo,hi): return round(cv2.countNonZero(cv2.inRange(hsv,np.array(lo),np.array(hi)))/total,4)
    color_features={"green_ratio":cr([25,20,15],[100,255,255]),"yellow_ratio":cr([14,35,45],[40,255,255]),
        "red_ratio":cr([0,45,35],[13,255,255])+cr([155,45,35],[180,255,255]),
        "white_ratio":cr([8,0,150],[55,65,255]),"brown_ratio":cr([11,30,55],[38,235,255]),
        "mean_sat":round(float(np.mean(hsv[:,:,1])),2),"mean_val":round(float(np.mean(hsv[:,:,2])),2)}
    return {"crop":crop,"emoji":crop_info["emoji"],"predicted_stage":stage,
            "description":crop_info["descriptions"].get(stage,""),
            "confidence_scores":conf,"color_features":color_features}

def classify_image(image_path, crop=None):
    img=cv2.imread(image_path)
    if img is None: raise FileNotFoundError(f"Cannot read: {image_path}")
    if crop is None:
        p=image_path.replace("\\","/").lower()
        crop="chilli" if "chilli" in p else ("corn" if "corn" in p else "tomato")
    result=_predict(img, crop)
    result["image"]=os.path.basename(image_path)
    return result

def classify_image_bytes(img_bytes, crop):
    arr=np.frombuffer(img_bytes,np.uint8)
    img=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Could not decode image")
    result=_predict(img, crop)
    result["image"]="uploaded_image"
    return result
