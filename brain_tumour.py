
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "brain_tumour"
MODEL_PATH = MODEL_DIR / "brain_tumour_model.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"

IMG_SIZE = (224, 224)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Brain tumour model not found. Train the model first."
    )

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        "Class names file not found. Train the model first."
    )

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    CLASS_NAMES = json.load(file)


def predict_brain_tumour(image_file):
    image = Image.open(image_file.stream)
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]

    model_score = float(predictions[predicted_index]) * 100

    return predicted_class, round(model_score, 2)
