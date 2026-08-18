from flask import Flask, render_template, request
from keras.models import load_model
from keras.preprocessing import image
import numpy as np
import io, re, base64
from PIL import Image
import os

app = Flask(__name__)

# Load your trained model
MODEL_PATH = "pneu_cnn_model.h5"
model = load_model(MODEL_PATH)

# Create upload folder if not exists
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    imagePath = None

    if request.method == 'POST':
        # 1️⃣ If user uploaded file
        if 'imagefile' in request.files and request.files['imagefile'].filename != '':
            img_file = request.files['imagefile']
            file_path = os.path.join(UPLOAD_FOLDER, img_file.filename)
            img_file.save(file_path)
            imagePath = file_path

        # 2️⃣ If user captured image using camera
        elif request.form.get('captured_image'):
            data_url = request.form.get('captured_image')
            # Remove "data:image/jpeg;base64," part
            match = re.search(r'base64,(.*)', data_url)
            if match:
                img_str = match.group(1)
                img_data = base64.b64decode(img_str)
                img = Image.open(io.BytesIO(img_data))
                file_path = os.path.join(UPLOAD_FOLDER, 'captured.jpg')
                img.save(file_path)
                imagePath = file_path

        # ✅ Predict only if imagePath is found
        if imagePath:
            img = image.load_img(imagePath, target_size=(224, 224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            result = model.predict(img_array)
            score = float(result[0][0])
            print("Model raw output:", score)  # To check in terminal

            if score > 0.6:
                prediction = "Positive"
            elif score < 0.4:
                prediction = "Negative"
            else:
                prediction = "Uncertain (Retake image)"

    return render_template('index.html', prediction=prediction, imagePath=imagePath)


if __name__ == '__main__':
    app.run(debug=True)
