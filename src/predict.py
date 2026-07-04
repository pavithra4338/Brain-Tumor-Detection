import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# Load trained model
model = tf.keras.models.load_model("models/best_model.keras")

# Class names
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

# Image path
img_path = input("Enter image path: ")

# Load image
img = image.load_img(img_path, target_size=(224,224))

img_array = image.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

img_array = preprocess_input(img_array)

# Prediction
prediction = model.predict(img_array)

predicted_class = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("\nPrediction :", class_names[predicted_class])

print("Confidence : {:.2f}%".format(confidence))