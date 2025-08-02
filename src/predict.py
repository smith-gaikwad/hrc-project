# In src/predict.py
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# --- 1. LOAD THE TRAINED MODEL ---
try:
    model = tf.keras.models.load_model('../models/mnist_cnn_model.keras')
except IOError:
    print("Error: Model not found. Please run train.py first to train and save the model.")
    exit()

# --- 2. LOAD DATA FOR PREDICTION ---
# We only need the test images to pick one for our prediction
(_, _), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# --- 3. SELECT AND PREPARE AN IMAGE ---
# You can change this index to test different images
image_index = 42
image_to_predict = test_images[image_index]
true_label = test_labels[image_index]

# Reshape and normalize the image to match the model's input format
image_for_model = image_to_predict.reshape(1, 28, 28, 1).astype('float32') / 255

# --- 4. MAKE A PREDICTION ---
prediction = model.predict(image_for_model)
predicted_digit = np.argmax(prediction)

print(f"Model Prediction: {predicted_digit}")
print(f"True Label: {true_label}")

# --- 5. VISUALIZE THE RESULT ---
plt.imshow(image_to_predict, cmap='gray')
plt.title(f"Predicted: {predicted_digit}, True: {true_label}")
plt.axis('off')
plt.show()