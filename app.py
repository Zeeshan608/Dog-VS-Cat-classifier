import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Dog vs Cat Classifier", page_icon="🐶")
st.title("🐶 Dog vs Cat Classifier 🐱")

@st.cache_resource
def load_interpreter():
    interpreter = tf.lite.Interpreter(model_path="dog_cat.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_interpreter()
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]
height, width = input_details["shape"][1], input_details["shape"][2]

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    arr = np.array(img.resize((width, height)), dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0).astype(input_details["dtype"])

    interpreter.set_tensor(input_details["index"], arr)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])[0]

    if output.size == 1:  # single sigmoid output
        dog_prob = float(output[0])
        label = "Dog" if dog_prob > 0.5 else "Cat"
        confidence = dog_prob if dog_prob > 0.5 else 1 - dog_prob
    else:  # two-class softmax (assumes order: cat, dog)
        idx = int(np.argmax(output))
        label = ["Cat", "Dog"][idx]
        confidence = float(output[idx])

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence:.2%}")
