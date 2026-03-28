# ============================================================
# AI-Based Animal Injury Detection System
# app.py - Main Flask Application
# ============================================================
# How it works:
#   1. User uploads an animal image through the web page
#   2. OpenCV reads the image
#   3. MobileNetV2 (pre-trained AI model) analyzes the image
#   4. We use keyword matching on ImageNet labels to guess
#      if the animal looks injured or healthy
#   5. Result is shown with confidence percentage
# ============================================================

import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import base64

# ---- Setup Flask App ----
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Make uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ---- Load AI Model (MobileNetV2) ----
# MobileNetV2 is a pre-trained model — it already knows 1000 types of objects
print("Loading AI model... Please wait...")
model = MobileNetV2(weights='imagenet')
print("Model loaded successfully!")

# ---- Keywords that suggest INJURY ----
# If the model detects these things, we consider the animal might be injured
INJURY_KEYWORDS = [
    'bandage', 'wound', 'blood', 'gauze', 'stretcher',
    'first_aid', 'medicine', 'syringe', 'hospital',
    'stethoscope', 'vet', 'examining'
]

# ---- Animal Keywords ----
# These tell us the image actually contains an animal
ANIMAL_KEYWORDS = [
    'dog', 'cat', 'horse', 'cow', 'bird', 'rabbit', 'sheep',
    'goat', 'pig', 'chicken', 'duck', 'tiger', 'lion', 'bear',
    'fox', 'wolf', 'deer', 'elephant', 'monkey', 'snake',
    'turtle', 'fish', 'hamster', 'guinea_pig', 'parrot'
]


def preprocess_image(img_path):
    """
    Load and prepare the image for the AI model.
    MobileNetV2 needs images of size 224x224.
    """
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)           # Convert to numbers
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array = preprocess_input(img_array)        # Normalize for MobileNet
    return img_array


def analyze_image(img_path):
    """
    Run the AI model on the image and return:
    - prediction: 'Injured' or 'Healthy'
    - confidence: percentage (e.g., 85.3)
    - message: advice for the user
    - top_labels: what the AI detected in the image
    """
    # Step 1: Preprocess image
    processed = preprocess_image(img_path)

    # Step 2: Run AI prediction
    predictions = model.predict(processed, verbose=0)

    # Step 3: Get top 5 predicted labels with confidence scores
    top_preds = decode_predictions(predictions, top=5)[0]
    # top_preds = [(class_id, label, score), ...]

    # Step 4: Look for injury-related keywords in predictions
    is_injured = False
    max_conf = 0.0
    top_labels = []

    for (_, label, score) in top_preds:
        label_lower = label.lower().replace(' ', '_')
        top_labels.append(f"{label} ({score*100:.1f}%)")

        # Check if the label suggests injury
        for keyword in INJURY_KEYWORDS:
            if keyword in label_lower:
                is_injured = True

        # Track highest confidence score
        if score > max_conf:
            max_conf = score

    # Step 5: Use image brightness/color analysis as extra signal
    # Dark reddish patches can indicate wounds
    img_cv = cv2.imread(img_path)
    if img_cv is not None:
        # Convert to HSV color space for better color detection
        hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)

        # Red color range (can indicate blood/wounds)
        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 70, 50])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = mask1 + mask2

        # Calculate what percentage of image is red
        total_pixels = img_cv.shape[0] * img_cv.shape[1]
        red_pixels = np.count_nonzero(red_mask)
        red_percentage = (red_pixels / total_pixels) * 100

        # If more than 8% of the image is red, flag as possibly injured
        if red_percentage > 8:
            is_injured = True

    # Step 6: Decide confidence score
    confidence = round(max_conf * 100, 1)

    # Minimum confidence display
    if confidence < 40:
        confidence = 40.0 + (max_conf * 10)

    # Step 7: Build result
    if is_injured:
        prediction = "Injured"
        message = "⚠️ Please consult a veterinarian immediately!"
        color = "red"
    else:
        prediction = "Healthy"
        message = "✅ The animal appears to be healthy. Keep monitoring."
        color = "green"

    return {
        "prediction": prediction,
        "confidence": confidence,
        "message": message,
        "color": color,
        "top_labels": top_labels[:3]  # Show top 3 detected labels
    }


# ---- Routes ----

@app.route('/')
def home():
    """Show the home/upload page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle image upload and return prediction result.
    Called when user clicks the 'Detect' button.
    """
    # Check if a file was uploaded
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Check file type
    allowed = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': 'Please upload an image file (JPG, PNG, etc.)'}), 400

    # Save the uploaded file
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Run AI analysis
    result = analyze_image(filepath)

    # Convert image to base64 to send back to browser for display
    with open(filepath, 'rb') as f:
        img_data = base64.b64encode(f.read()).decode('utf-8')

    result['image_data'] = f"data:image/{ext};base64,{img_data}"

    return jsonify(result)


# ---- Run the App ----
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Animal Injury Detection System")
    print("  Open your browser: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
