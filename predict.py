import tensorflow as tf
import numpy as np
import cv2
import os

model = tf.keras.models.load_model("medical_model.h5")

img_path = "data/test/normal/IM-0001-0001.jpeg"

if not os.path.exists(img_path):
    print("Image not found. Check file path.")
    exit()

img = cv2.imread(img_path)

if img is None:
    print("Unable to read image.")
    exit()

img = cv2.resize(img, (150, 150))
img = img / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)

if prediction[0][0] > 0.5:
    print("PNEUMONIA DETECTED")
else:
    print("NORMAL")
