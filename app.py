
from flask import Flask, request, jsonify
import cv2
import numpy as np

app = Flask(__name__)

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

@app.route('/detect', methods=['POST'])
def detect_face():
    file = request.files['image']
    img_array = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    return jsonify({"faces_detected": len(faces)})

if __name__ == '__main__':
    app.run(debug=True)
