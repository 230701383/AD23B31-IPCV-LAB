"""
Greenhouse ML Web App — v2 (ML-based classifier)
Run: python app.py  →  open http://localhost:5000
"""
import os, base64
import cv2, numpy as np
from flask import Flask, render_template, request, jsonify
from classifier import classify_image_bytes, CROP_STAGES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

def b64(img_bgr):
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()

def process(image_bytes, crop):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image — please upload a valid JPG/PNG")

    # Run ML classification
    result = classify_image_bytes(image_bytes, crop)

    # Create color overlay visualizations
    vis = cv2.resize(img, (300, 300))
    hsv = cv2.cvtColor(vis, cv2.COLOR_BGR2HSV)

    def mask_overlay(img, mask, bgr, alpha=0.55):
        o = img.copy(); o[mask > 0] = bgr
        return cv2.addWeighted(img, 1 - alpha, o, alpha, 0)

    g_mask  = cv2.inRange(hsv, np.array([25, 20, 15]),  np.array([100, 255, 255]))
    y_mask  = cv2.inRange(hsv, np.array([14, 35, 45]),  np.array([40,  255, 255]))
    r1_mask = cv2.inRange(hsv, np.array([0,  45, 35]),  np.array([13,  255, 255]))
    r2_mask = cv2.inRange(hsv, np.array([155, 45, 35]), np.array([180, 255, 255]))
    r_mask  = cv2.bitwise_or(r1_mask, r2_mask)

    info = CROP_STAGES[crop]

    return {
        "crop":           crop,
        "emoji":          result["emoji"],
        "stage":          result["predicted_stage"],
        "description":    result["description"],
        "color":          info["color"],
        "scores":         result["confidence_scores"],
        "features":       result["color_features"],
        "original_b64":   b64(vis),
        "green_b64":      b64(mask_overlay(vis, g_mask,  (0, 200, 0))),
        "yellow_b64":     b64(mask_overlay(vis, y_mask,  (0, 220, 220))),
        "red_b64":        b64(mask_overlay(vis, r_mask,  (0, 60, 220))),
        "descriptions":   info["descriptions"],
    }

@app.route("/")
def index():
    return render_template("index.html",
                           crops=list(CROP_STAGES.keys()),
                           crop_info=CROP_STAGES)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    f = request.files["image"]
    crop = request.form.get("crop", "tomato").lower()
    if crop not in CROP_STAGES:
        return jsonify({"error": f"Unknown crop: {crop}"}), 400
    try:
        return jsonify(process(f.read(), crop))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n🌱 Greenhouse ML Classifier — v2")
    print("   http://localhost:5000\n")
    # Pre-load all models at startup
    from classifier import load_model
    for crop in CROP_STAGES:
        try:
            load_model(crop)
            print(f"   ✅ {crop} model loaded")
        except FileNotFoundError as e:
            print(f"   ❌ {e}")
    print()
    app.run(debug=True, port=5000)
