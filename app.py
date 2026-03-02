# app.py

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Fashion MNIST Classifier",
    page_icon="👕",
    layout="centered"
)

st.title("👕 Fashion MNIST Image Classifier")
st.write("Upload an image of a clothing item and the model will classify it.")

# -----------------------------
# Load Model (Cached)
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("fashion_mnist_cnn.keras")
    return model

model = load_model()

# -----------------------------
# Class Names
# -----------------------------
class_names = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# -----------------------------
# Image Upload
# -----------------------------
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    # Open image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # -----------------------------
    # Preprocessing
    # -----------------------------
    image = image.convert('L')          # Convert to grayscale
    image = image.resize((28, 28))      # Resize to 28x28
    image_array = np.array(image) / 255.0  # Normalize
    image_array = image_array.reshape(1, 28, 28, 1)

    # -----------------------------
    # Prediction
    # -----------------------------
    prediction = model.predict(image_array)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    st.subheader("Prediction Result")
    st.write(f"**Predicted Class:** {class_names[predicted_class]}")
    st.write(f"**Confidence:** {confidence:.4f}")

    # -----------------------------
    # Probability Chart
    # -----------------------------
    st.subheader("Class Probabilities")
    
    probabilities = prediction[0]

    fig, ax = plt.subplots()
    ax.barh(class_names, probabilities)
    ax.set_xlim([0, 1])
    ax.set_xlabel("Probability")
    ax.set_title("Softmax Output Probabilities")

    st.pyplot(fig)

else:
    st.info("Please upload an image to begin.")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.write("Model: Convolutional Neural Network trained on Fashion MNIST dataset.")
