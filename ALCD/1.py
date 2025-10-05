import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

# Load dataset (MNIST handwritten digits)
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

# CNN expects 3D input (H, W, Channels) → reshape and normalize
train_images = train_images.reshape((60000, 28, 28, 1)).astype("float32") / 255.0
test_images = test_images.reshape((10000, 28, 28, 1)).astype("float32") / 255.0

# Build CNN
model = models.Sequential([
    # Convolution layer: extracts local features (edges, curves)
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),  # reduces size, keeps important info

    # Another conv layer: learns more complex features
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Flatten and connect to dense layers
    layers.Flatten(),
    layers.Dense(64, activation="relu"),  # learns patterns for classification
    layers.Dense(10, activation="softmax")  # output = 10 classes (digits 0-9)
])

# Compile and train
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history = model.fit(train_images, train_labels, epochs=5,
                    validation_data=(test_images, test_labels))
