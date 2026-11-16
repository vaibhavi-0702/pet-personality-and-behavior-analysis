"""Prediction utilities for FurSense AI.

Important: the corrected train_model.py adds a Rescaling(1./255) layer
inside the model. This module detects that layer and avoids normalizing the
image twice. It also reads the exact class order written during training.
"""
from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pet_personality_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMG_SIZE = 128

_model = None
_class_names = None
_model_has_rescaling = None


def load_model():
    """Load the Keras model once and detect its input preprocessing."""
    global _model, _model_has_rescaling
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train_model.py first."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        # The fixed training script puts Rescaling inside the Sequential model.
        # Older models may not contain it, so support both model formats.
        _model_has_rescaling = any(
            isinstance(layer, tf.keras.layers.Rescaling)
            for layer in _model.layers
        )
    return _model


def load_class_names(output_count):
    """Read class order saved by train_model.py; never guess label order."""
    global _class_names
    if _class_names is None:
        if CLASS_NAMES_PATH.exists():
            with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
                _class_names = json.load(file)
        else:
            # image_dataset_from_directory sorts folder names alphabetically.
            # This fallback is only for models trained before class_names.json.
            _class_names = ["Angry", "Other", "Sad", "happy"]
    if len(_class_names) != output_count:
        raise ValueError(
            "The saved class_names.json does not match the model output size. "
            "Retrain the model and keep class_names.json beside it."
        )
    return _class_names


def preprocess_image(image_source):
    """Decode an uploaded image and prepare a batch in the model's expected scale."""
    model = load_model()
    try:
        with Image.open(image_source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    # If Rescaling is already inside the model, pass pixels in 0..255.
    # Otherwise normalize here for older models trained without that layer.
    if not _model_has_rescaling:
        array = array / 255.0

    return np.expand_dims(array, axis=0)


def predict_image(image_source):
    model = load_model()
    batch = preprocess_image(image_source)
    scores = np.asarray(model.predict(batch, verbose=0))[0]

    if scores.ndim != 1:
        raise ValueError("Unexpected model output shape. Check the saved CNN model.")

    class_names = load_class_names(len(scores))
    best_index = int(np.argmax(scores))
    probabilities = {
        name: round(float(score) * 100, 2)
        for name, score in zip(class_names, scores)
    }

    return {
        "prediction": class_names[best_index],
        "confidence": round(float(scores[best_index]) * 100, 2),
        "probabilities": probabilities,
    }
