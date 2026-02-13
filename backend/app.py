from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import numpy as np
import joblib
from PIL import Image
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import Input
from tensorflow.keras.applications.efficientnet import preprocess_input

# ----------------------------
# INITIAL SETUP
# ----------------------------
app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "BreaKHis_40X_XGBoost.pkl")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ----------------------------
# FEATURE EXTRACTOR (grayscale)
# ----------------------------
input_tensor = Input(shape=(300, 300, 1))
feature_extractor = EfficientNetB3(
    weights=None, include_top=False, pooling='avg', input_tensor=input_tensor
)

# ----------------------------
# LOAD XGBoost MODEL
# ----------------------------
xgb_model = joblib.load(MODEL_PATH)

# ----------------------------
# PREPROCESS IMAGE
# ----------------------------
def preprocess_image(img_path):
    img = Image.open(img_path).convert('L')  # grayscale
    img = img.resize((300, 300))
    img_array = np.array(img).reshape(300, 300, 1)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array.astype(np.float32)
    img_array = preprocess_input(img_array)  # important: match training preprocessing
    return img_array

# ----------------------------
# EXTRACT FEATURES
# ----------------------------
def extract_features(img_path):
    img_array = preprocess_image(img_path)
    features = feature_extractor.predict(img_array)
    return features.reshape(1, -1)

# ----------------------------
# API ROUTES
# ----------------------------
@app.route("/")
def index():
    return jsonify({"message": "Breast Cancer Classifier Backend Running"})

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    try:
        features = extract_features(file_path)
        probabilities = xgb_model.predict_proba(features)[0]
        predicted_class = int(np.argmax(probabilities))
        class_map = {0: "Benign", 1: "Malignant"}
        label = class_map.get(predicted_class)
        confidence = float(np.max(probabilities)) * 100

        return jsonify({
            "filename": file.filename,
            "prediction": label,
            "confidence": f"{confidence:.2f}%"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

# ----------------------------
# RUN APP
# ----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
