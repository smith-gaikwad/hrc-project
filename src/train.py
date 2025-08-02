# In src/train.py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import os

# --- 1. SETUP ---
# Create a directory to save the model if it doesn't exist
# Note: We use '../models' because we will run this script from the 'src' directory
if not os.path.exists('../models'):
    os.makedirs('../models')

# --- 2. LOAD AND PREPARE DATA ---
# Load the MNIST dataset of handwritten digits
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values from 0-255 to 0-1
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

# Convert labels to one-hot encoding (e.g., 5 becomes [0,0,0,0,0,1,0,0,0,0])
train_labels = tf.keras.utils.to_categorical(train_labels)
test_labels = tf.keras.utils.to_categorical(test_labels)

# --- 3. BUILD THE CNN MODEL ---
model = Sequential([
    # First convolutional layer: learns basic features like edges
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)), # Downsamples the image

    # Second convolutional layer: learns more complex patterns
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    # Flatten the 2D image data to a 1D vector
    Flatten(),

    # A dense layer for classification
    Dense(64, activation='relu'),

    # Output layer with 10 neurons (one for each digit), using softmax for probability
    Dense(10, activation='softmax')
])

# --- 4. COMPILE AND TRAIN THE MODEL ---
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("Starting model training...")
model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_split=0.1)

# --- 5. EVALUATE AND SAVE ---
print("\nEvaluating model on test data...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f'\nTest accuracy: {test_acc:.4f}')

# Save the entire model to a single file
model.save('../models/mnist_cnn_model.keras')
print("Model saved successfully to models/mnist_cnn_model.keras")