# FruitVision — Digital Image Processing Laboratory & Fruit Classification

FruitVision is a B.Tech Digital Image Processing (DIP) laboratory web application combining interactive OpenCV/pixel-level image processing experiments with a local TensorFlow/Keras **ResNet50** fruit classifier trained on the **Fruit-262 (v7)** dataset.

---

## Core Modules

- **Dashboard (`/`)**: Quick access to curated fruit specimens and live DIP preview.
- **Upload & Analyse (`/analysis`)**: Upload any fruit image (or select a sample), run DIP algorithms, inspect RGB/grayscale histograms, inspect individual pixel coordinates/intensities, and run local Keras fruit classification when model weights are installed.
- **DIP Laboratory (`/dip-lab`)**: Interactive workbench for all 11 DIP techniques, adjustable algorithm parameters, optional Gaussian/Salt-and-Pepper noise injection, and multi-step sequential DIP pipeline builder.
- **Fruit Samples (`/library`)**: Curated single-fruit specimens tailored to edge detection, segmentation, colour processing, contrast enhancement, spatial filtering, morphology, and surface analysis.
- **Saved Analyses (`/history`)**: Search, filter, inspect, export CSV, or delete saved experiment records.
- **Statistics (`/analytics`)**: Execution time, operation usage, colour channel averages, and segmentation metrics across saved analyses.
- **Lab Reports (`/reports`)**: Structured, printable B.Tech laboratory report (Experiment Name, Aim, Algorithm, Input/Output Images, Parameters, Observations, Result & Conclusion).
- **Model Info (`/model-info`)**: Inspect model architecture, Fruit-262 class labels, normalization mode, local `.keras` reload, and upload/manage model weights or class label files.
- **About Project (`/about`)**, **DIP Documentation (`/help`)**, and **Settings (`/settings`)**.

### Supported DIP Algorithms (11)
1. **Grayscale Conversion** (`standard`, `luminosity` ITU-R BT.709, `desaturate`)
2. **RGB Channel Decomposition** (`red`, `green`, `blue`, `all_split`)
3. **Gaussian Spatial Smoothing** (adjustable kernel size & sigma)
4. **Median Non-Linear Filtering** (adjustable kernel size)
5. **Histogram Equalization & CLAHE** (global or tile-based CLAHE on luminance channel)
6. **Linear Contrast, Brightness & Gamma Correction** (`alpha`, `beta`, `gamma`)
7. **Binarization & Thresholding** (`otsu`, `binary`, `binary_inv`, `adaptive_gaussian`, `adaptive_mean`)
8. **Canny Edge Detection** (lower/upper thresholds, aperture size, L2 gradient)
9. **Sobel Gradient Edge Detection** (magnitude, `Gx`, `Gy`, kernel size 3/5, threshold)
10. **RGB to HSV Transformation** (`full`, `hue`, `saturation`, `value`)
11. **Fruit Morphological Segmentation** (`otsu_morphology`, `manual_threshold`, `color_range_hsv` with `opening_closing`, `opening`, `closing`, `erosion`, `dilation`, `gradient`)

Plus optional **Gaussian** / **Salt-and-Pepper** input noise injection, **Original vs Processed 0–255 Histogram Comparison**, **Pixel Inspector** `(X, Y, R, G, B, Gray)`, and **Multi-Step Processing Pipeline**.

---

## Verified ResNet50 Model Specifications

| Property | Verified Training Value |
|---|---|
| Dataset | Fruit-262 (`aelchimminut/fruits262`, version 7) |
| Classes | **262** unique fruit classes (`abiu` → `zucchini`) |
| Dataset Size | 225,639 images (180,512 train / 45,127 validation) |
| Architecture | `Input → Data Augmentation → ResNet50 preprocess_input → ResNet50 → GlobalAveragePooling → Dropout → Dense(262)` |
| Input Shape | `100 × 100 × 3` RGB (`float32`), bilinear resize |
| Input Range | `0–255` raw float32 (`ML_NORMALIZATION=0_255`) — **do not divide by 255** and **do not apply external `preprocess_input`** (already embedded inside the `.keras` model) |
| Output | 262 linear logits (`SparseCategoricalCrossentropy(from_logits=True)`) |
| Inference | `training=False`, softmax applied **once** |
| TensorFlow | `tensorflow==2.19.0` |

---

## Model & Class Label File Placement

Place your custom-trained model file in the exact path below before starting the Python backend:

```text
backend/
└── ml_models/
    ├── fruit_classification_model.keras   <-- Place your trained .keras file here
    └── class_names.json                   <-- Included (verified 262 Fruit-262 labels in sorted training order)
```

> **Note:** If `fruit_classification_model.keras` is not placed yet, all 11 DIP algorithms, histograms, pixel inspection, history, analytics, and lab reports continue to work normally. The classification endpoint safely returns HTTP `503` (`"Model not loaded"`) and never returns simulated predictions.

---

## Windows Installation & Execution Guide

### Prerequisites (Windows 10 / 11)
1. **Python 3.10, 3.11, or 3.12 (64-bit)**
   - **Important:** `tensorflow==2.19.0` on Windows requires **Python 3.9–3.12** (Python 3.13 is not supported by TF 2.19.0 wheels).
   - Verify in PowerShell or Command Prompt:
     ```powershell
     python --version
     ```
2. **Node.js 18 LTS or 20 LTS** (includes `npm`)
   - Verify:
     ```powershell
     node --version
     npm --version
     ```
3. **Microsoft Visual C++ Redistributable (x64)** — required by TensorFlow on Windows if not already installed.

---

### Step 1 — Place Your Trained Keras Model

Copy your trained `.keras` file into:
```text
backend\ml_models\fruit_classification_model.keras
```
Verify that `backend\ml_models\class_names.json` is present alongside it (262 labels).

---

### Step 2 — Set Up & Start the Python FastAPI Backend (Terminal 1)

Open **PowerShell** in the project root folder (`FruitVision`):

```powershell
# 1. Create a Python virtual environment
python -m venv .venv

# 2. Activate the virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt with `.venv\Scripts\activate.bat`.)*

```powershell
# 3. Upgrade pip and install backend dependencies (TensorFlow 2.19.0 + OpenCV + FastAPI)
python -m pip install --upgrade pip
pip install -r backend\requirements.txt

# 4. (Optional) Copy backend environment template
copy backend\.env.example backend\.env

# 5. Start the FastAPI server on http://127.0.0.1:8000
python backend\run.py
```

Verify the FastAPI backend is running by opening:
- API Docs: `http://127.0.0.1:8000/docs`
- Model Status: `http://127.0.0.1:8000/api/v1/model/status`

When `fruit_classification_model.keras` is present and valid, `/api/v1/model/status` will report:
- `"is_trained": true`
- `"num_classes": 262`
- `"model_output_classes": 262`
- `"class_count_mismatch": false`
- `"normalization": "0_255"`

---

### Step 3 — Install & Start the Frontend Connected to FastAPI (Terminal 2)

Open a **second PowerShell terminal** in the project root folder:

```powershell
# 1. Install frontend Node dependencies
npm install

# 2. Point the frontend to the Python/FastAPI backend and start the dev server
$env:VITE_API_BASE_URL="http://127.0.0.1:8000/api/v1"
npm run dev
```

If using **Command Prompt (`cmd.exe`)** instead of PowerShell:
```cmd
npm install
set VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
npm run dev
```

Open **`http://localhost:3000`** in your browser.

> **Tip:** You can also change or test the backend URL anytime inside the app at **Settings → API Endpoint** (set to `http://127.0.0.1:8000/api/v1` and click **Save**).

---

### Optional — Standalone Node.js Mode (DIP Only, No Python Required)

If you only need to demonstrate the 11 DIP algorithms without Python/TensorFlow installed:
```powershell
npm install
npm run dev
```
Open `http://localhost:3000`. All DIP algorithms, pipelines, histograms, pixel inspector, saved analyses, and lab reports run via the built-in Node.js backend (`sharp` + pure TypeScript DIP kernels), while Keras classification remains cleanly disabled (`"Model not loaded"`) with zero simulated predictions.

---

## Key API Endpoints (`/api/v1`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Backend health check |
| `GET` | `/api/v1/dip/operations` | List all 11 supported DIP operations and parameters |
| `POST` | `/api/v1/dip/process` | Execute a single DIP operation (returns stats, histograms, image URLs) |
| `POST` | `/api/v1/dip/pipeline` | Execute a sequential multi-step DIP pipeline |
| `GET` | `/api/v1/dip/files/{category}/{filename}` | Serve uploaded or processed images |
| `GET` | `/api/v1/dip/download/{filename}` | Download processed JPEG image |
| `GET` | `/api/v1/history` | List/search/filter saved analyses |
| `GET` | `/api/v1/history/{record_id}` | Fetch detailed analysis record & histogram |
| `DELETE` | `/api/v1/history/{record_id}` | Delete a single analysis record |
| `DELETE` | `/api/v1/history/actions/clear` | Clear all analysis records |
| `GET` | `/api/v1/analytics/summary` | Aggregate metrics for Statistics page |
| `GET` | `/api/v1/model/status` | Active model architecture, shape, labels, and load status |
| `POST` | `/api/v1/model/reload` | Reload local `.keras` model and `class_names.json` |
| `POST` | `/api/v1/model/predict` | Run real Keras ResNet50 classification (returns top-3 + inference time) |
| `POST` | `/api/v1/model/upload` | Upload `.keras`, `.h5`, or TF.js `model.json` + shards |
| `POST` | `/api/v1/model/classes` | Upload/replace class labels JSON |
| `PATCH` | `/api/v1/model/config` | Update normalization or input resolution |
| `DELETE` | `/api/v1/model` | Unload/remove active model |

---

## Troubleshooting (Windows)

- **`pip install tensorflow==2.19.0` says "No matching distribution found"**: Ensure `python --version` is **3.10, 3.11, or 3.12 (64-bit)**. Python 3.13 is not supported by TensorFlow 2.19.0.
- **Browser shows `"Model not loaded"`**: Confirm `backend\ml_models\fruit_classification_model.keras` exists, then click **Reload Local Model** in **Model Info** or restart `python backend\run.py`. Also verify **Settings → API Endpoint** is set to `http://127.0.0.1:8000/api/v1`.
- **Port 3000 or 8000 already in use**: Set `$env:API_PORT="8001"` before running `python backend\run.py` and update `VITE_API_BASE_URL` to `http://127.0.0.1:8001/api/v1`.
- **Class count mismatch error**: `backend\ml_models\class_names.json` must contain exactly 262 unique labels matching the model's `Dense(262)` output dimension.
