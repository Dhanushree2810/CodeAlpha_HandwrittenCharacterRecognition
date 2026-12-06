
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# Page configuration
st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️"
)

st.title("Handwritten Character Recognition")
st.write(
    "Upload a handwritten digit or alphabet "
    "and let the CNN predict the character."
)

# Load the trained models
@st.cache_resource
def load_models():
    digit_model = tf.keras.models.load_model(
        "handwritten_digit_model.keras"
    )

    alphabet_model = tf.keras.models.load_model(
        "handwritten_alphabet_model.keras"
    )

    return digit_model, alphabet_model

digit_model, alphabet_model = load_models()

# Select recognition type
recognition_type = st.selectbox(
    "Choose recognition type",
    ["Digits (0–9)", "Alphabets (A–Z)"]
)

# Upload image
uploaded_file = st.file_uploader(
    "Upload a handwritten character image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Read and display the uploaded image
    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded Image",
        width=250
    )

    # Convert image to grayscale and enhance contrast
    image = ImageOps.autocontrast(image)

    # White background -> black background
    if np.array(image).mean() > 127:
        image = ImageOps.invert(image)

    # Resize to 28x28
    image = image.resize((28, 28))

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    # Add batch and channel dimensions
    image_array = image_array.reshape(
        1, 28, 28, 1
    )

    # Make prediction
    if recognition_type == "Digits (0–9)":

        predictions = digit_model.predict(
            image_array,
            verbose=0
        )

        predicted_character = str(
            np.argmax(predictions[0])
        )

    else:

        predictions = alphabet_model.predict(
            image_array,
            verbose=0
        )

        predicted_index = np.argmax(
            predictions[0]
        )

        # Convert index 0–25 to A–Z
        predicted_character = chr(
            predicted_index + ord("A")
        )

    confidence = np.max(
        predictions[0]
    ) * 100

    # Display prediction
    st.success(
        f"Predicted Character: {predicted_character}"
    )

    st.write(
        f"Confidence: {confidence:.2f}%"
    )
