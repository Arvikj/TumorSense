
import tensorflow as tf
from io import BytesIO
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Activation
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from flask import Flask, jsonify, request, render_template

app = Flask(__name__)

LABELS = ['Glioma', 'Meningioma', 'None', 'Pituitary']
device = 'cpu'

resnet_model = load_model('./models/TumorDetection.h5')

def preprocess_image(image_bytes):
    img = load_img(BytesIO(image_bytes), target_size=(256, 256))
    img = img_to_array(img)
    img = img / 255.0  # normalize pixel values
    img = np.expand_dims(img, axis=0)  # add batch dimension
    return img

def get_prediction(image_bytes):
    tensor = preprocess_image(image_bytes=image_bytes)
    y_hat = resnet_model.predict(tensor)
    print(y_hat)
    class_id = tf.math.argmax(y_hat, axis=1)
    return str(int(class_id)), LABELS[int(class_id)]

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        file = request.files['file']
        img_bytes = file.read()
        class_id, class_name = get_prediction(img_bytes)
        return jsonify({'class_id': class_id, 'class_name': class_name})

if __name__ == '__main__':
    app.run(debug=True)