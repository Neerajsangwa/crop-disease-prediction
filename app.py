import os
import io
import json
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify, render_template
from PIL import Image
from collections import OrderedDict

app = Flask(__name__)

# =========================
# CONFIG
# =========================

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "model_fp16.tflite"

# =========================
# LOAD TFLITE MODEL ONLY ONCE
# =========================

print("Loading TFLite model...")

interpreter = tf.lite.Interpreter(
    model_path=MODEL_PATH
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TFLite model loaded successfully.")

# =========================
# LOAD CLASS NAMES
# =========================

with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

# =========================
# HELPER FUNCTIONS
# =========================

def get_treatment_protocol(disease_name):

    if "healthy" in disease_name.lower():

        return [
            "Maintain current watering schedule.",
            "Continue regular nutrient monitoring.",
            "Ensure optimal sunlight exposure."
        ]

    return [
        "Isolate the affected plants immediately.",
        "Prune and safely destroy infected leaves.",
        "Apply suitable fungicides or bactericides.",
        "Improve air circulation around plants."
    ]


def calculate_severity(confidence, is_healthy):

    if is_healthy:
        return 0

    return int(confidence * 100 * 0.85 + 10)


def normalize_crop_name(raw_crop):

    cleaned = (
        raw_crop
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        .lower()
    )

    alias_map = {
        "gauva": "Guava",
        "guava": "Guava",
        "bellpepper": "Bell Pepper",
        "pepper bell": "Bell Pepper",
    }

    if cleaned in alias_map:
        return alias_map[cleaned]

    return " ".join(word.capitalize() for word in cleaned.split())


def extract_crop_from_class_name(class_name):

    if "__" in class_name:
        crop = class_name.split("__", 1)[0]

    elif "_" in class_name:
        crop = class_name.split("_", 1)[0]

    else:
        crop = class_name

    return normalize_crop_name(crop)

# =========================
# SUPPORTED CROPS
# =========================

SUPPORTED_CROPS = sorted(
    OrderedDict.fromkeys(
        extract_crop_from_class_name(label)
        for label in CLASS_NAMES
    ).keys()
)

# =========================
# IMAGE PREPROCESSING
# =========================

def preprocess_image(image):

    # Resize to model input size
    image = image.resize((128, 128))

    # Convert image to numpy array
    img_array = np.array(image)

    # Normalize
    img_array = img_array.astype(np.float32) / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# =========================
# PREDICTION FUNCTION
# =========================

def predict_disease(img_array):

    # Set input tensor
    interpreter.set_tensor(
        input_details[0]['index'],
        img_array
    )

    # Run inference
    interpreter.invoke()

    # Get output tensor
    predictions = interpreter.get_tensor(
        output_details[0]['index']
    )

    score = predictions[0]

    predicted_class_idx = np.argmax(score)

    confidence = float(np.max(score))

    return predicted_class_idx, confidence

# =========================
# ROUTES
# =========================

@app.route('/')
def home():

    return render_template(
        'index.html',
        supported_crops=SUPPORTED_CROPS
    )

@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return jsonify({
            'error': 'No image provided'
        }), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({
            'error': 'No selected file'
        }), 400

    try:

        # Read image
        img_bytes = file.read()

        image = Image.open(
            io.BytesIO(img_bytes)
        ).convert('RGB')

        # Preprocess image
        img_array = preprocess_image(image)

        # Predict
        predicted_class_idx, confidence = predict_disease(img_array)

        # Get class name
        predicted_class = CLASS_NAMES[predicted_class_idx]

        # Split crop and disease
        if "__" in predicted_class:

            crop, disease = predicted_class.split("__", 1)

        elif "_" in predicted_class:

            crop, disease = predicted_class.split("_", 1)

        else:

            crop = predicted_class
            disease = "Unknown"

        crop = crop.replace("_", " ").title()

        disease = disease.replace("_", " ").title()

        is_healthy = "Healthy" in disease

        severity = calculate_severity(
            confidence,
            is_healthy
        )

        treatment = get_treatment_protocol(disease)

        return jsonify({

            'success': True,

            'crop': crop,

            'disease': disease,

            'confidence': f"{confidence * 100:.2f}%",

            'severity': f"{severity}%",

            'is_healthy': is_healthy,

            'treatment': treatment
        })

    except Exception as e:

        print(f"Prediction Error: {e}")

        return jsonify({
            'error': str(e)
        }), 500

# =========================
# MAIN
# =========================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )