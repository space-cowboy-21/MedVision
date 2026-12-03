from flask import Flask, request, jsonify, render_template
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
import numpy as np
from brain_tumour import predict_brain_tumour

#application config
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pneumonia" / "pneumonia_model.keras"
IMG_SIZE = (224, 224)
ALLOWED_EXTENSION = {"jpg", "jpeg", "png"}


#load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)
print("MedVision pneumonia model loaded successfully")


#file validation
def allowed_file(filename):

    extension = Path(filename.replace("\\", "/")).suffix.lower()

    print("Received filename:", repr(filename))
    print("Detected extension:", repr(extension))

    return extension in {".jpg", ".jpeg", ".png"}


#img preprocessing
def preprocess_image(image_file):

    image = Image.open(image_file.stream)

    image = image.convert("RGB")

    image = image.resize(IMG_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# home route

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# pneumonia prediction route
@app.route("/predict/pneumonia", methods=["POST"])
def predict_pneumonia():

    result = None
    score = None
    error = None

    if "image" not in request.files:
        error = "No image uploaded."

    else:
        image_file = request.files["image"]

        if image_file.filename == "":
            error = "Please select an image."

        elif not allowed_file(image_file.filename):
            error = "Only JPG, JPEG and PNG files are allowed."

        else:
            try:
                image_array = preprocess_image(image_file)

                prediction = float(
                    model.predict(image_array, verbose=0)[0][0]
                )

                if prediction >= 0.5:
                    result = "PNEUMONIA"
                    score = round(prediction * 100, 2)
                else:
                    result = "NORMAL"
                    score = round((1 - prediction) * 100, 2)

            except (UnidentifiedImageError, OSError, ValueError):
                error = "Invalid or unreadable image."

            except Exception:
                app.logger.exception("Prediction error")
                error = "An error occurred during prediction."

    return render_template(
        "index.html",
        result=result,
        score=score,
        error=error
    )


#brin_tumour routes

@app.route("/predict/brain_tumour", methods=["POST"])
def predict_brain_tumour_route():
    brain_result = None
    brain_score = None
    brain_error = None

    if "brain_image" not in request.files:
        brain_error = "No MRI image uploaded."
    else:
        image_file = request.files["brain_image"]

        if image_file.filename == "":
            brain_error = "Please select an MRI image."

        elif not allowed_file(image_file.filename):
            brain_error = "Only JPG, JPEG and PNG files are allowed."

        else:
            try:
                brain_result, brain_score = predict_brain_tumour(image_file)

            except (OSError, ValueError):
                brain_error = "Invalid or unreadable MRI image."

            except Exception:
                app.logger.exception("Brain tumour prediction error")
                brain_error = "An error occurred during prediction."

    return render_template(
        "index.html",
        brain_result=brain_result,
        brain_score=brain_score,
        brain_error=brain_error
    )


# filesize error
@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        error="Image exceeds the 10 MB limit."
    ), 413

# run app
if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )








