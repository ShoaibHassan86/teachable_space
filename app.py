import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(page_title="Teachable Machine", layout="wide")

# --- Global Variables ---
IMAGE_SIZE = 64
MIN_IMAGES_PER_CLASS = 10
classes = {}
linear_model = None
cnn_model = None

# --- Sidebar: Class Management ---
st.sidebar.header("1. Data Collection")
class_name = st.sidebar.text_input("Enter Class Name:")
if st.sidebar.button("Add Class"):
    if class_name and class_name not in classes:
        classes[class_name] = []
        st.sidebar.success(f"Class '{class_name}' added!")

st.sidebar.write("Current Classes:")
for cname, imgs in classes.items():
    st.sidebar.write(f"{cname}: {len(imgs)} images")

# --- Upload / Capture Images ---
st.header("Capture / Upload Images")

uploaded_files = st.file_uploader("Upload images for selected class", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

selected_class = st.selectbox("Select class to add images", list(classes.keys()) if classes else ["No class"])

if uploaded_files and selected_class != "No class":
    for file in uploaded_files:
        img = Image.open(file).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
        classes[selected_class].append(np.array(img)/255.0)
    st.success(f"Uploaded {len(uploaded_files)} images to class '{selected_class}'")

# --- Training ---
st.header("2. Train Models")

def prepare_dataset(classes_dict):
    X, y = [], []
    class_names = list(classes_dict.keys())
    for idx, cname in enumerate(class_names):
        for img in classes_dict[cname]:
            X.append(img)
            y.append(idx)
    if len(X) == 0:
        return None, None
    X = np.array(X)
    y = tf.keras.utils.to_categorical(y, num_classes=len(class_names))
    return X, y

epochs = st.number_input("Epochs", min_value=5, max_value=50, value=20)

if st.button("Train Models"):
    X, y = prepare_dataset(classes)
    if X is None or len(classes) < 2:
        st.error(f"Need at least 2 classes with {MIN_IMAGES_PER_CLASS} images each.")
    else:
        st.info("Training Linear Model...")
        # Linear model: simple dense
        linear_model = tf.keras.Sequential([
            tf.keras.layers.Flatten(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
            tf.keras.layers.Dense(len(classes), activation='softmax')
        ])
        linear_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        linear_model.fit(X, y, epochs=epochs)
        st.success("Linear Model Trained!")

        st.info("Training CNN Model...")
        cnn_model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(8, 3, activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Conv2D(16, 3, activation='relu'),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(len(classes), activation='softmax')
        ])
        cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        cnn_model.fit(X, y, epochs=epochs)
        st.success("CNN Model Trained!")

# --- Predictions ---
st.header("3. Predict Images")
predict_file = st.file_uploader("Upload an image to predict", type=['png', 'jpg', 'jpeg'])

if predict_file and linear_model and cnn_model:
    img = Image.open(predict_file).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    input_array = np.expand_dims(np.array(img)/255.0, axis=0)

    linear_pred = linear_model.predict(input_array)
    cnn_pred = cnn_model.predict(input_array)
    class_names = list(classes.keys())

    st.subheader("Linear Model Prediction")
    st.write(f"Class: {class_names[np.argmax(linear_pred)]}, Confidence: {np.max(linear_pred)*100:.2f}%")

    st.subheader("CNN Model Prediction")
    st.write(f"Class: {class_names[np.argmax(cnn_pred)]}, Confidence: {np.max(cnn_pred)*100:.2f}%")
