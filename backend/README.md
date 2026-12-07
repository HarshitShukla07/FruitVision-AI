# FruitVision - Python / FastAPI Backend Service

Digital Image Processing (DIP) and TensorFlow/Keras fruit classification backend built with **FastAPI**, **OpenCV**, **TensorFlow / Keras**, **NumPy**, **Pillow**, and **SQLite / SQLAlchemy**.

---

## Folder Structure

```text
backend/
├── app/
│   ├── api/v1/endpoints/
│   │   ├── analytics.py          # Aggregated metrics from saved SQLite records
│   │   ├── dip.py                # OpenCV DIP operations, transforms & downloads
│   │   ├── health.py             # Service uptime & engine health
│   │   ├── history.py            # Search, filtering, record details & deletion
│   │   └── model.py              # Keras ResNet50 status, predict, reload & config
│   ├── core/config.py            # Paths, upload limits, normalization & CORS config
│   ├── db/                       # SQLAlchemy models & SQLite session
│   ├── schemas/                  # Pydantic contracts for DIP, history & model
│   └── services/
│       ├── dip_service.py        # OpenCV DIP algorithms & metric extraction
│       └── inference_service.py  # Singleton TensorFlow/Keras ResNet50 classifier
├── ml_models/
│   ├── fruit_classification_model.keras  # <-- Place your trained ResNet50 model here
│   ├── class_names.json                  # <-- Matching class names JSON (exact training order)
│   └── class_labels.json                 # Preserved 262-class fallback reference
├── processed/
├── uploads/
├── requirements.txt
└── run.py
```

---

## Placing Your Custom-Trained ResNet50 Model Locally

1. Place your trained Keras model file at:
   `backend/ml_models/fruit_classification_model.keras`
2. Verify `backend/ml_models/class_names.json` contains the exact **262** unique **Fruit-262** (dataset version 7) class names in `sorted(os.listdir(train_dir))` order (`"abiu"` … `"zucchini"`). This file is already installed and validated.
3. Install Python dependencies (Python 3.10–3.12 with TensorFlow 2.19.0 recommended):
   ```bash
   pip install -r backend/requirements.txt
   ```
4. Start the FastAPI backend (from the project root):
   ```bash
   python backend/run.py
   ```
   - Backend API URL: `http://127.0.0.1:8000/api/v1`
   - Swagger Docs: `http://127.0.0.1:8000/docs`
5. Start the React frontend in a second terminal:
   ```bash
   npm install
   VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1 npm run dev
   ```

### Verified Model Specifications (Fruit-262 v7)
- **Dataset**: Fruit-262 (`aelchimminut/fruits262`, version 7) — 262 classes, 225,639 images (180,512 train / 45,127 validation).
- **Architecture**: `Input → Data Augmentation → ResNet50 preprocess_input → ResNet50 → Global Average Pooling → Dropout → Dense(262)`.
- **Runtime**: TensorFlow 2.19.0, loaded once with `keras.models.load_model(..., compile=False)` and executed with `training=False`.
- **Input Preprocessing**: Bilinear resize to `100 × 100`, RGB conversion, raw `float32` pixel values in **`[0, 255]`** (no division by 255 and no duplicate external `preprocess_input`, because ResNet50 `preprocess_input` is already embedded inside the saved `.keras` model).
- **Output Activation**: Applies numerically stable `softmax` **once** to the 262 linear output logits (trained with `SparseCategoricalCrossentropy(from_logits=True)`) and returns predicted fruit name, confidence percentage, top-3 predictions, and real inference time in milliseconds.
- **Missing Model Safety**: If `fruit_classification_model.keras` is not present, the API returns `"Model not loaded"` cleanly without crashing, and all Digital Image Processing features continue working normally.
