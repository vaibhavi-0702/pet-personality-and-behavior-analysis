# FurSense AI — corrected application files

## Important findings from the supplied ZIP

- `app.py` was missing, so the browser's `/predict` request had no Flask route.
- `predict.py` contained constants only; it did not load the CNN or run inference.
- `preprocess.py` built a model but did not preprocess or inspect the dataset.
- The validation images are stored in `dataset/valid/valid/<class>/`; the revised training script detects this nested layout.
- The `happy` folder is lowercase. The model class order is alphabetical: `Angry`, `Other`, `Sad`, `happy`. The prediction code maps the last label to the display name `Happy`.
- The previous training script did not normalize pixel values. The revised model includes `Rescaling(1/255)` and the prediction code applies the same normalization.

## Setup

1. Keep your existing `dataset/` directory in this project root.
2. Keep or copy the supplied `pet_personality_model.keras` into this project root if you want to test the old model. **For correct predictions with the revised preprocessing, retrain using the revised `train_model.py` first.** The old model was trained without the new normalization layer, so it is not compatible with the revised prediction preprocessing.
3. Create and activate a virtual environment.
4. Install dependencies:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Command Prompt:
   # .venv\Scripts\activate.bat
   pip install -r requirements.txt
   ```

5. Inspect the dataset:

   ```bash
   python preprocess.py
   ```

6. Train the CNN (this creates/replaces `pet_personality_model.keras`):

   ```bash
   python train_model.py
   ```

7. Evaluate it:

   ```bash
   python test_model.py
   ```

8. Start the website:

   ```bash
   python app.py
   ```

9. Open `http://127.0.0.1:5000` in your browser.

## Folder layout

```text
FurSense AI/
├── app.py
├── predict.py
├── preprocess.py
├── train_model.py
├── test_model.py
├── requirements.txt
├── dataset/
│   ├── train/<class>/
│   ├── valid/valid/<class>/   # nested layout is detected
│   └── test/<class>/
├── pet_personality_model.keras
├── templates/index.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## Important ML limitation

The four output categories are the labels in the supplied dataset. A CNN trained on these images can identify visual similarity to those labels; it cannot reliably determine a pet's actual internal emotional state from one photograph. Dataset quality, class balance, duplicate images across splits, and test-set independence affect real-world performance. Review these before presenting accuracy as evidence of reliable behaviour detection.
