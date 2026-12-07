from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status

from backend.app.core.config import settings
from backend.app.schemas.model import (
    ModelConfigUpdateRequest,
    ModelPredictionResponse,
    ModelStatusResponse,
)
from backend.app.services.inference_service import classifier_service

router = APIRouter()

MAX_IMAGE_BYTES = settings.MAX_FILE_SIZE_MB * 1024 * 1024
MAX_MODEL_BYTES = 500 * 1024 * 1024


@router.get("/status", response_model=ModelStatusResponse)
def get_model_status():
    """
    Returns current TensorFlow/Keras classifier status.
    Reports 'Model not loaded' cleanly if fruit_classification_model.keras is missing,
    and flags any mismatch between class_names.json count and model output neurons.
    """
    return classifier_service.get_status()


@router.post("/reload", response_model=ModelStatusResponse)
def reload_local_model():
    """
    Reloads backend/ml_models/fruit_classification_model.keras and class_names.json from disk
    without restarting the FastAPI server.
    """
    classifier_service.load_model()
    return classifier_service.get_status()


@router.post("/predict", response_model=ModelPredictionResponse)
async def predict_fruit(file: UploadFile = File(...)):
    """
    Runs genuine TensorFlow/Keras ResNet50 inference on an uploaded fruit image.
    Returns predicted class, confidence, top-3 predictions, and actual inference time.
    Never returns simulated or placeholder predictions.
    """
    current_status = classifier_service.get_status()

    if not current_status.weights_found or current_status.model_format is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "MODEL_NOT_LOADED",
                "message": "Model not loaded",
                "is_trained": False,
                "status": "Model not loaded",
            },
        )

    if current_status.class_count_mismatch:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "CLASS_COUNT_MISMATCH",
                "message": current_status.validation_message
                or "Class labels count does not match model output dimensions.",
                "num_classes": current_status.num_classes,
                "model_output_classes": current_status.model_output_classes,
            },
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds the {settings.MAX_FILE_SIZE_MB} MB upload limit.",
        )

    try:
        return classifier_service.predict_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )


@router.post("/upload", response_model=ModelStatusResponse)
async def upload_keras_model(
    model_file: UploadFile = File(...),
    class_file: Optional[UploadFile] = File(None),
    normalization: Optional[str] = Form(None),
):
    """Uploads and activates a .keras or .h5 model file directly in the Python backend."""
    model_bytes = await model_file.read()
    if not model_bytes or len(model_bytes) > MAX_MODEL_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or oversized model file.",
        )

    class_bytes = await class_file.read() if class_file is not None else None
    try:
        return classifier_service.save_uploaded_model_bytes(
            model_bytes=model_bytes,
            model_filename=model_file.filename or "fruit_classification_model.keras",
            class_bytes=class_bytes,
            class_filename=class_file.filename if class_file else None,
            normalization=normalization,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/classes", response_model=ModelStatusResponse)
async def update_class_labels(class_file: UploadFile = File(...)):
    """Replaces backend/ml_models/class_names.json and re-validates against model output neurons."""
    raw_bytes = await class_file.read()
    try:
        return classifier_service.update_class_labels_bytes(
            raw_bytes, class_file.filename or "class_names.json"
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.patch("/config", response_model=ModelStatusResponse)
def update_model_config(payload: ModelConfigUpdateRequest):
    """Updates preprocessing normalization mode (auto, resnet50_caffe, 0_1, -1_1, 0_255)."""
    if not payload.normalization:
        return classifier_service.get_status()
    try:
        return classifier_service.set_normalization(payload.normalization)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.delete("", response_model=ModelStatusResponse)
def remove_model(clear_classes: bool = Query(False)):
    """Removes the active model file while preserving class_names.json by default."""
    return classifier_service.remove_model(preserve_classes=not clear_classes)
