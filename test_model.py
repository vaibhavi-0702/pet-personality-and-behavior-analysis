"""Evaluate the trained model with a classification report and confusion matrix."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pet_personality_model.keras"
TEST_DIR = BASE_DIR / "dataset" / "test"
IMG_SIZE = 128
BATCH_SIZE = 32


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run train_model.py first.")
    model = tf.keras.models.load_model(MODEL_PATH)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )
    class_names = test_ds.class_names
    loss, accuracy = model.evaluate(test_ds, verbose=1)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    print("\n========== MODEL PERFORMANCE ==========")
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(xticks_rotation=45, cmap="Purples", values_format="d")
    plt.title("FurSense AI - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
