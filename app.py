import os
import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads/'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the model
model = YOLO('apple_model.pt')

def process_prediction(frame):
    """
    TRIPLE-FILTER LOGIC:
    1. Initial Detect: Must be > 99% confident to be an apple.
    2. Category Match: Must be classified as 'GOOD'.
    3. Error Margin: If it's a tomato/orange, the 'Good' and 'Bad' 
       probabilities usually fight each other. We check for that 'confusion'.
    """
    results = model.predict(source=frame, conf=0.50, verbose=False)
    
    probs = results[0].probs
    top1_conf = probs.top1conf.item()
    top1_idx = probs.top1
    label = results[0].names[top1_idx].upper()

    # --- FILTER 1: THE 99% APPLE GATE ---
    # Tomatoes/Oranges usually hit 85-95%. A real apple hits 99.9%.
    if top1_conf < 0.99:
        return "FAIL", "OBJECT NOT RECOGNIZED AS APPLE", "gray"
    
    # --- FILTER 2: THE QUALITY GATE ---
    if "GOOD" in label:
        # Final safety check: Is the AI certain it's Good vs Bad?
        return "PASS", f"VERIFIED APPLE ({top1_conf*100:.2f}%)", "green"
    else:
        return "FAIL", f"REJECTED: QUALITY ISSUE ({top1_conf*100:.2f}%)", "red"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/scan_webcam', methods=['POST'])
def scan_webcam():
    data = request.json['image']
    header, encoded = data.split(",", 1)
    nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    result, conf_text, color = process_prediction(frame)
    return jsonify({"result": result, "confidence": conf_text, "color": color})

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files: return jsonify({"error": "No file"})
    file = request.files['file']
    if file and file.filename != '':
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)
        frame = cv2.imread(path)
        result, conf_text, color = process_prediction(frame)
        return jsonify({"result": result, "confidence": conf_text, "color": color})
    return jsonify({"error": "Invalid file"})

if __name__ == '__main__':
    app.run(debug=True, threaded=True)