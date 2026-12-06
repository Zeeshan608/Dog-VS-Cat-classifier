<div align="center">

# 🐶 Dog vs Cat Classifier 🐱

**A deep learning web app that tells you whether a picture shows a dog or a cat.**

Built with transfer learning (MobileNetV2) and served with Streamlit.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/TensorFlow-Lite-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

---

## 📸 Preview

<div align="center">

<img src="screenshot.png" alt="Dog vs Cat Classifier web app" width="600">

</div>

---

## ✨ Features

- **Instant predictions:** upload a picture and get a result in seconds.
- **Confidence score:** see how sure the model is, not just a label.
- **Easy upload:** supports JPG, JPEG, and PNG images on desktop and mobile.
- **Lightweight model:** the TFLite model is only a few MB, so it loads fast and runs on free hosting.

---

## 🧠 How It Works

```
Picture ──► Resize to 224×224 ──► MobileNetV2 (pre-trained) ──► Dense layer ──► Dog or Cat
```

1. You upload a picture in the app.
2. The picture is resized to 224 × 224 pixels and normalized.
3. The TFLite model returns a number between 0 and 1. Close to **1** means **dog**, close to **0** means **cat**.
4. The app shows the predicted label with its confidence.

### Model details

| Item | Details |
|---|---|
| Approach | Transfer learning |
| Base model | MobileNetV2 (ImageNet weights, frozen) |
| Input size | 224 × 224 × 3 |
| Data augmentation | Random flip, rotation, and zoom |
| Output layer | 1 neuron with sigmoid activation |
| Loss / Optimizer | Binary cross-entropy / Adam (learning rate 0.001) |
| Training | Up to 5 epochs with early stopping |
| Data split | 80% train, 10% validation, 10% test |
| Test accuracy | **99.16%** |

---

## 🛠️ Tech Stack

| Part | Tools |
|---|---|
| Model training | Python, TensorFlow, Keras, scikit-learn, pandas, NumPy (Google Colab) |
| Model format | TensorFlow Lite |
| Web app | Streamlit, Pillow, NumPy |
| Hosting | Streamlit Community Cloud |

---

## 📂 Project Structure

```
dog-vs-cat-classifier/
├── app.py              # Streamlit app
├── dog_cat.tflite      # Trained TFLite model
├── requirements.txt    # Python packages
├── screenshot.png      # Preview image
└── README.md
```

---

## 🚀 Run It Locally

**1. Clone the repository**

```bash
git clone https://github.com/Zeeshan608/dog-vs-cat-classifier.git
cd dog-vs-cat-classifier
```

**2. Install the packages**

```bash
pip install -r requirements.txt
```

**3. Start the app**

```bash
streamlit run app.py
```

**4. Open your browser** at `http://localhost:8501`

> Use Python 3.11 or 3.12. TensorFlow does not support newer versions yet.

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app**, choose this repository, and set the main file to `app.py`.
4. Under **Advanced settings**, select **Python 3.12** (or 3.11).
5. Click **Deploy**.

---

##
