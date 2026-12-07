from typing import Optional, List
from pydantic import BaseModel


class ModelStatusResponse(BaseModel):
    is_trained: bool = False
    classes_loaded: bool = False
    status: str = "Model not loaded"
    model_format: Optional[str] = None
    model_url: Optional[str] = None
    architecture: str = "ResNet50 (Fruit-262, Keras Classifier)"
    input_resolution: List[int] = [100, 100, 3]
    channels_first: bool = False
    normalization: str = "0_255"
    detected_preprocessing: Optional[str] = (
        "Embedded ResNet50 preprocess_input inside Keras model — raw RGB float32 [0, 255]"
    )
    output_activation: Optional[str] = "linear_logits"
    model_output_classes: Optional[int] = 262
    num_classes: int = 0
    class_count_mismatch: bool = False
    validation_message: Optional[str] = None
    target_classes: List[str] = []
    weights_path: str
    labels_path: Optional[str] = None
    weights_found: bool = False
    required_weight_files: List[str] = []
    stored_weight_files: List[str] = []
    missing_weight_files: List[str] = []
    validation_accuracy: Optional[float] = None
    validation_loss: Optional[float] = None
    last_checkpoint_timestamp: Optional[str] = None
    instructions: str = (
        "Place your trained Keras model at backend/ml_models/fruit_classification_model.keras "
        "and matching class list at backend/ml_models/class_names.json, then restart or reload."
    )


class ModelPredictionItem(BaseModel):
    index: int
    label: str
    confidence: float


class ModelPredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    top_predictions: List[ModelPredictionItem]
    inference_time_ms: float
    input_shape_used: List[int]
    normalization_used: str
    model_format: str
    output_activation: str = "linear_logits_softmax"


class ModelConfigUpdateRequest(BaseModel):
    normalization: Optional[str] = None


class ModelPredictionErrorResponse(BaseModel):
    error: str = "MODEL_NOT_LOADED"
    message: str = (
        "Model not loaded. Place backend/ml_models/fruit_classification_model.keras "
        "and a matching class_names.json file to enable classification. "
        "All Digital Image Processing operations remain fully functional."
    )
    status_code: int = 503
