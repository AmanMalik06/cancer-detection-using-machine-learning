import os
import tempfile

import numpy as np
from django.conf import settings
from django.shortcuts import render
from PIL import Image
from tensorflow.keras.models import load_model

INPUT_SHAPE = (128, 128, 3)
CLASS_NAMES = ["Benign", "Malignant", "Normal"]

INFO = {
    "Normal": "The CT scan appears to show no signs of abnormalities.",
    "Malignant": "The CT scan indicates a malignant lesion. Please consult an oncologist.",
    "Benign": "The CT scan suggests a benign growth. Regular monitoring is recommended.",
}

# Example CT slices (IQ-OTH/NCCD) shown on the page so anyone can try it
SAMPLES = [("samples/lung/benign_96.jpg", "Benign"), ("samples/lung/benign_97.jpg", "Benign"),
           ("samples/lung/benign_98.jpg", "Benign"), ("samples/lung/malignant_6.jpg", "Malignant"),
           ("samples/lung/malignant_98.jpg", "Malignant"), ("samples/lung/malignant_99.jpg", "Malignant")]

# Load the model once when the server starts, not on every request
try:
    model = load_model(os.path.join(settings.MODEL_DIR, "lung_cancer.h5"))
except Exception as e:
    model = None
    print(f"Error loading lung model: {e}")


def preprocess_image(image_path):
    # convert("RGB") so greyscale or RGBA scans don't break the input shape
    image = Image.open(image_path).convert("RGB")
    image = image.resize(INPUT_SHAPE[:2])
    image = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(image, axis=0)


def predict_image(image_path):
    if model is None:
        raise RuntimeError("The lung model could not be loaded.")
    prediction = model.predict(preprocess_image(image_path), verbose=0)
    index = int(np.argmax(prediction, axis=1)[0])
    return CLASS_NAMES[index], float(np.max(prediction))


def lung_cancer_detection(request):
    context = {"result": None, "confidence": None, "error": None, "info": None,
               "active": "lung", "samples": SAMPLES}

    if request.method == "POST" and "file" in request.FILES:
        file = request.FILES["file"]
        suffix = os.path.splitext(file.name)[1].lower()
        fd, file_path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as dest:
                for chunk in file.chunks():
                    dest.write(chunk)

            predicted_class, confidence = predict_image(file_path)
            context["result"] = predicted_class
            context["confidence"] = round(confidence * 100, 1)
            context["info"] = INFO.get(predicted_class, "Unknown result. Please consult a specialist.")
        except Exception:
            context["error"] = "Couldn't read that file. Please upload a CT scan as a JPG or PNG image."
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    return render(request, "lungcancer.html", context)
