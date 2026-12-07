import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
PROCESSED_DIR = BASE_DIR / "processed"
ML_MODELS_DIR = BASE_DIR / "ml_models"

# Ensure runtime directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    APP_NAME: str = "FruitVision AI - DIP Engine"
    API_V1_STR: str = "/api/v1"
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/fruitvision.db")
    UPLOAD_DIR: Path = UPLOAD_DIR
    PROCESSED_DIR: Path = PROCESSED_DIR
    ML_MODELS_DIR: Path = ML_MODELS_DIR
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "15"))
    ALLOWED_EXTENSIONS: set = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    
    # ML model paths (custom-trained ResNet50 Keras classifier â€” Fruit-262 v7)
    ML_MODEL_PATH: str = os.getenv(
        "ML_MODEL_PATH", str(ML_MODELS_DIR / "fruit_classification_model.tflite")
    )
    ML_LABELS_PATH: str = os.getenv(
        "ML_LABELS_PATH", str(ML_MODELS_DIR / "class_names.json")
    )
    # Default 0_255 because ResNet50 preprocess_input is embedded inside the saved Keras model.
    # Allowed overrides: 0_255 | auto | 0_1 | -1_1 | resnet50_caffe
    ML_NORMALIZATION: str = os.getenv("ML_NORMALIZATION", "0_255")

    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*"
    ]


settings = Settings()

