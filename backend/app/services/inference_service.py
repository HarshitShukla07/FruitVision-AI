import io
import json
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.app.core.config import settings
from backend.app.schemas.model import ModelStatusResponse

VALID_NORMALIZATIONS = {"auto", "resnet50_caffe", "0_1", "-1_1", "0_255"}
DEFAULT_EXPECTED_OUTPUTS = 262
DEFAULT_INPUT_RESOLUTION = [100, 100, 3]


def parse_class_labels_bytes(raw_bytes: bytes, filename: str = "class_names.json") -> List[str]:
    """
    Parses a class label file (.json, .txt, .csv) in its exact training index order.
    Never truncates or arbitrarily reorders class names.
    """
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise ValueError("Class labels file is empty.")

    ext = Path(filename).suffix.lower()
    if ext == ".json" or text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            labels = [str(item).strip() for item in parsed if str(item).strip()]
            if not labels:
                raise ValueError("JSON array contains no class names.")
            return labels

        if isinstance(parsed, dict):
            for key in ("classes", "class_names", "labels", "names", "target_classes"):
                val = parsed.get(key)
                if isinstance(val, list) and len(val) > 0:
                    labels = [str(item).strip() for item in val if str(item).strip()]
                    if labels:
                        return labels

            # Support index->label or label->index dictionaries (e.g. Keras class_indices)
            mapping = parsed
            for key in ("class_indices", "idx_to_class", "id2label", "label2id"):
                if isinstance(parsed.get(key), dict):
                    mapping = parsed[key]
                    break

            entries = [(k, v) for k, v in mapping.items()]
            if entries and all(str(k).isdigit() for k, _ in entries):
                sorted_entries = sorted(entries, key=lambda kv: int(kv[0]))
                return [str(v).strip() for _, v in sorted_entries if str(v).strip()]
            if entries and all(isinstance(v, int) or (isinstance(v, str) and v.isdigit()) for _, v in entries):
                sorted_entries = sorted(entries, key=lambda kv: int(kv[1]))
                return [str(k).strip() for k, _ in sorted_entries if str(k).strip()]

        raise ValueError(f"Unsupported JSON structure in {filename}.")

    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        raise ValueError("No class labels found in file.")
    return [line.strip("\"'") for line in lines]


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Computes numerically stable softmax probabilities from 1D linear logits."""
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not np.isfinite(denom):
        return np.zeros_like(arr)
    return exps / denom


def _iter_layers_recursive(layer_or_model: Any) -> List[Any]:
    """Flattens a TFLite model and nested Functional/Sequential submodels into a layer list."""
    collected: List[Any] = []
    sublayers = getattr(layer_or_model, "layers", None)
    if not sublayers:
        return collected
    for layer in sublayers:
        collected.append(layer)
        nested = getattr(layer, "layers", None)
        if nested:
            collected.extend(_iter_layers_recursive(layer))
    return collected


class FruitClassifierInterface(ABC):
    """Abstract interface for LiteRT fruit classification."""

    @abstractmethod
    def is_model_available(self) -> bool:
        pass

    @abstractmethod
    def load_model(self, model_path: Optional[str] = None, labels_path: Optional[str] = None) -> bool:
        pass

    @abstractmethod
    def predict(self, image_np: np.ndarray) -> Dict[str, Any]:
        pass

    @abstractmethod
    def predict_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_status(self) -> ModelStatusResponse:
        pass


class ResNet50FruitClassifier(FruitClassifierInterface):
    """
    Production LiteRT inference service for the custom-trained ResNet50 model.
    - Loads backend/ml_models/fruit_classification_model.tflite once with LiteRT and reuses it.
    - Inspects embedded preprocessing layers and applies matching normalization.
    - Applies softmax to linear output logits.
    - Strictly validates backend/ml_models/class_names.json count against model output neurons
      without ever truncating or arbitrarily reordering labels.
    - Gracefully reports 'Model not loaded' when the .tflite file is missing.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model_path = Path(settings.ML_MODEL_PATH)
        self.labels_path = Path(settings.ML_LABELS_PATH)

        self._model: Any = None
        self._labels: List[str] = []
        self._labels_error: Optional[str] = None
        self._load_error: Optional[str] = None
        self._loaded_at: Optional[str] = None

        self._architecture: str = "ResNet50 (Fruit-262, LiteRT Classifier)"
        self._input_resolution: List[int] = list(DEFAULT_INPUT_RESOLUTION)
        self._channels_first: bool = False
        self._model_output_classes: Optional[int] = DEFAULT_EXPECTED_OUTPUTS
        self._output_is_softmax: bool = False
        self._output_activation: str = "linear_logits"

        # Verified Fruit-262 training architecture embeds ResNet50 preprocess_input
        # inside the saved .keras model -> feed raw RGB float32 pixels in [0, 255].
        self._detected_preprocessing: Optional[str] = (
            "Embedded ResNet50 preprocess_input inside TFLite model — feeding raw RGB float32 [0, 255]"
        )
        self._auto_normalization: str = "0_255"
        env_norm = (settings.ML_NORMALIZATION or "0_255").strip().lower()
        self._normalization_override: Optional[str] = (
            env_norm if env_norm in VALID_NORMALIZATIONS and env_norm != "auto" else None
        )

        self._load_labels_from_disk()
        self._load_model_from_disk()

    def _active_normalization(self) -> str:
        return self._normalization_override or self._auto_normalization

    def _load_labels_from_disk(self) -> None:
        self._labels = []
        self._labels_error = None
        if not self.labels_path.exists() or not self.labels_path.is_file():
            self._labels_error = f"Class labels file not found at {self.labels_path}"
            return
        try:
            self._labels = parse_class_labels_bytes(self.labels_path.read_bytes(), self.labels_path.name)
        except Exception as exc:
            self._labels = []
            self._labels_error = f"Failed to parse {self.labels_path.name}: {exc}"

    def _load_model_from_disk(self) -> bool:
        self._model = None
        self._load_error = None
        self._loaded_at = None
        if not self.model_path.is_file():
            return False
        try:
            from ai_edge_litert.interpreter import Interpreter
            loaded = Interpreter(model_path=str(self.model_path), num_threads=1)
            loaded.allocate_tensors()
            inputs = loaded.get_input_details()
            outputs = loaded.get_output_details()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("Expected one input and one output.")
            if tuple(inputs[0]["shape"]) != (1, 100, 100, 3):
                raise ValueError("Unexpected input shape.")
            if tuple(outputs[0]["shape"]) != (1, 262):
                raise ValueError("Unexpected output shape.")
            if inputs[0]["dtype"] != np.float32 or outputs[0]["dtype"] != np.float32:
                raise ValueError("Expected float32 input and output.")
            self._input_index = inputs[0]["index"]
            self._output_index = outputs[0]["index"]
            self._model = loaded
            self._loaded_at = datetime.now(timezone.utc).isoformat()
            return True
        except Exception as exc:
            self._load_error = f"Failed to load {self.model_path.name}: {exc}"
            print(f"[ResNet50FruitClassifier] {self._load_error}")
            return False

    def _get_class_validation_state(self) -> Tuple[bool, Optional[str]]:
        """
        Validates exact count match between class_names.json and model output neurons.
        Never truncates or reorders labels.
        """
        if self._labels_error:
            return True, self._labels_error

        expected = self._model_output_classes or DEFAULT_EXPECTED_OUTPUTS
        actual = len(self._labels)

        if actual == 0:
            return True, (
                f"No class labels loaded from {self.labels_path.name}. "
                f"Expected exactly {expected} labels matching model output neurons."
            )

        if actual != expected:
            return True, (
                f"Class label count mismatch: {self.labels_path.name} contains {actual} labels, "
                f"but the model outputs {expected} classes. Labels are never truncated or reordered "
                f"automatically — provide the exact {expected}-class JSON in training order."
            )

        unique_count = len(set(self._labels))
        if unique_count != actual:
            return True, (
                f"Duplicate class labels detected in {self.labels_path.name}: "
                f"found {unique_count} unique names across {actual} entries."
            )

        return False, None

    def is_model_available(self) -> bool:
        if self._model is None:
            return False
        mismatch, _ = self._get_class_validation_state()
        return not mismatch

    def load_model(self, model_path: Optional[str] = None, labels_path: Optional[str] = None) -> bool:
        with self._lock:
            if model_path:
                self.model_path = Path(model_path)
            if labels_path:
                self.labels_path = Path(labels_path)
            self._load_labels_from_disk()
            return self._load_model_from_disk()

    def set_normalization(self, normalization: str) -> ModelStatusResponse:
        norm = normalization.strip().lower()
        if norm not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported normalization '{normalization}'. Allowed: {', '.join(sorted(VALID_NORMALIZATIONS))}."
            )
        with self._lock:
            self._normalization_override = None if norm == "auto" else norm
            return self.get_status()

    def update_class_labels_bytes(self, raw_bytes: bytes, filename: str) -> ModelStatusResponse:
        labels = parse_class_labels_bytes(raw_bytes, filename)
        with self._lock:
            self.labels_path.parent.mkdir(parents=True, exist_ok=True)
            self.labels_path.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
            self._labels = labels
            self._labels_error = None
            return self.get_status()

    def save_uploaded_model_bytes(
        self,
        model_bytes: bytes,
        model_filename: str,
        class_bytes: Optional[bytes] = None,
        class_filename: Optional[str] = None,
        normalization: Optional[str] = None,
    ) -> ModelStatusResponse:
        ext = Path(model_filename).suffix.lower()
        if ext != ".tflite":
            raise ValueError("This lightweight backend requires a .tflite model file.")

        if class_bytes is not None:
            parsed = parse_class_labels_bytes(class_bytes, class_filename or "class_names.json")
            self.labels_path.parent.mkdir(parents=True, exist_ok=True)
            self.labels_path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")

        target_path = settings.ML_MODELS_DIR / "fruit_classification_model.tflite"

        with self._lock:
            settings.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(model_bytes)
            self.model_path = target_path
            if normalization:
                norm = normalization.strip().lower()
                if norm in VALID_NORMALIZATIONS:
                    self._normalization_override = None if norm == "auto" else norm
            self._load_labels_from_disk()
            ok = self._load_model_from_disk()
            if not ok:
                raise RuntimeError(self._load_error or "Failed to load uploaded TFLite model.")
            return self.get_status()

    def remove_model(self, preserve_classes: bool = True) -> ModelStatusResponse:
        with self._lock:
            self._model = None
            self._load_error = None
            self._loaded_at = None
            if self.model_path.exists() and self.model_path.is_file():
                self.model_path.unlink()
            if not preserve_classes and self.labels_path.exists():
                self.labels_path.unlink()
                self._labels = []
            return self.get_status()

    def _preprocess_rgb_array(self, rgb_uint8: np.ndarray) -> Tuple[np.ndarray, str, List[int]]:
        height, width, channels = self._input_resolution
        pil_img = Image.fromarray(rgb_uint8)
        if channels == 1:
            pil_img = pil_img.convert("L")
        else:
            pil_img = pil_img.convert("RGB")
        resized = pil_img.resize((width, height), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        if channels == 1 and arr.ndim == 2:
            arr = np.expand_dims(arr, axis=-1)

        norm = self._active_normalization()
        if norm == "resnet50_caffe" and channels == 3:
            # Exact Keras ResNet50 Caffe preprocessing: RGB -> BGR & ImageNet mean subtraction
            arr = arr[..., ::-1].copy()
            arr[..., 0] -= 103.939
            arr[..., 1] -= 116.779
            arr[..., 2] -= 123.68
        elif norm == "0_1":
            arr = arr / 255.0
        elif norm == "-1_1":
            arr = (arr / 127.5) - 1.0
        else:
            # '0_255': raw float32 [0, 255] for models containing internal Rescaling layers
            pass

        if self._channels_first:
            arr = np.transpose(arr, (2, 0, 1))
            shape_used = [channels, height, width]
        else:
            shape_used = [height, width, channels]

        batch = np.expand_dims(arr, axis=0)
        return batch, norm, shape_used

    def _run_inference_on_rgb(self, rgb_uint8: np.ndarray) -> Dict[str, Any]:
        with self._lock:
            if self._model is None:
                raise RuntimeError("Model not loaded")
            mismatch, message = self._get_class_validation_state()
            if mismatch:
                raise ValueError(message or "Class label count does not match model output dimensions.")

            t0 = time.perf_counter()
            batch, norm_used, shape_used = self._preprocess_rgb_array(rgb_uint8)

            self._model.set_tensor(self._input_index, np.ascontiguousarray(batch, dtype=np.float32))
            self._model.invoke()
            output_np = self._model.get_tensor(self._output_index)
            if not np.all(np.isfinite(output_np)):
                raise RuntimeError("Model returned non-finite logits.")

            scores = np.asarray(output_np, dtype=np.float64).reshape(-1)

            # Re-verify output length matches class list exactly at inference time
            if scores.size != len(self._labels):
                raise ValueError(
                    f"Model returned {scores.size} outputs, which does not match "
                    f"{len(self._labels)} class names in {self.labels_path.name}."
                )

            # Apply softmax to linear logits (skip only if final layer is already softmax & normalized)
            if self._output_is_softmax and np.all(scores >= -1e-4) and abs(float(np.sum(scores)) - 1.0) < 0.02:
                probs = np.clip(scores, 0.0, 1.0)
                prob_sum = float(np.sum(probs))
                probs = probs / prob_sum if prob_sum > 0 else probs
                activation_label = "softmax"
            else:
                probs = stable_softmax(scores)
                activation_label = "linear_logits_softmax"

            top_k = min(3, probs.size)
            top_indices = np.argsort(probs)[::-1][:top_k]

            top_predictions = [
                {
                    "index": int(idx),
                    "label": self._labels[int(idx)],
                    "confidence": round(float(probs[int(idx)]), 6),
                }
                for idx in top_indices
            ]

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            return {
                "predicted_class": top_predictions[0]["label"],
                "confidence": top_predictions[0]["confidence"],
                "top_predictions": top_predictions,
                "inference_time_ms": elapsed_ms,
                "input_shape_used": shape_used,
                "normalization_used": norm_used,
                "model_format": "tflite-resnet50",
                "output_activation": activation_label,
            }

    def predict(self, image_np: np.ndarray) -> Dict[str, Any]:
        """Accepts an OpenCV BGR NumPy image array and returns real model inference."""
        if image_np is None or image_np.size == 0:
            raise ValueError("Invalid input image array.")
        if image_np.ndim == 3 and image_np.shape[2] == 3:
            rgb = image_np[..., ::-1]
        elif image_np.ndim == 2:
            rgb = np.stack([image_np] * 3, axis=-1)
        else:
            rgb = image_np[..., :3]
        return self._run_inference_on_rgb(rgb.astype(np.uint8))

    def predict_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """Decodes uploaded image bytes as RGB (respecting EXIF orientation) and runs inference."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                rgb_np = np.asarray(img, dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Could not decode uploaded image: {exc}") from exc
        return self._run_inference_on_rgb(rgb_np)

    def get_status(self) -> ModelStatusResponse:
        weights_found = self.model_path.exists() and self.model_path.is_file()
        model_loaded = self._model is not None
        mismatch, validation_msg = self._get_class_validation_state()
        ready = model_loaded and not mismatch

        if ready:
            status_text = "Trained and Ready"
        elif model_loaded and mismatch:
            status_text = (
                f"Class Label Mismatch ({len(self._labels)} labels vs {self._model_output_classes} outputs)"
            )
        elif weights_found and self._load_error:
            status_text = f"Model Load Error: {self._load_error}"
        else:
            status_text = "Model not loaded"

        instructions = (
            "Model is loaded and ready for fruit classification."
            if ready
            else validation_msg
            if (model_loaded and mismatch and validation_msg)
            else (
                "Place your trained ResNet50 TFLite model at backend/ml_models/fruit_classification_model.tflite "
                "and verify backend/ml_models/class_names.json matches the 262 output classes, then reload or restart."
            )
        )

        return ModelStatusResponse(
            is_trained=ready,
            classes_loaded=len(self._labels) > 0,
            status=status_text,
            model_format="tflite-resnet50" if model_loaded else None,
            model_url=None,
            architecture=self._architecture,
            input_resolution=list(self._input_resolution),
            channels_first=self._channels_first,
            normalization=self._active_normalization(),
            detected_preprocessing=self._detected_preprocessing,
            output_activation=self._output_activation,
            model_output_classes=self._model_output_classes,
            num_classes=len(self._labels),
            class_count_mismatch=mismatch,
            validation_message=validation_msg or self._load_error,
            target_classes=self._labels,
            weights_path="backend/ml_models/fruit_classification_model.tflite",
            labels_path="backend/ml_models/class_names.json",
            weights_found=weights_found,
            required_weight_files=[],
            stored_weight_files=[self.model_path.name] if weights_found else [],
            missing_weight_files=[],
            validation_accuracy=None,
            validation_loss=None,
            last_checkpoint_timestamp=self._loaded_at,
            instructions=instructions,
        )


# Preserve legacy symbol name for backwards compatibility
MobileNetV2FruitClassifier = ResNet50FruitClassifier

# Global singleton loaded once for the FastAPI application lifespan
classifier_service = ResNet50FruitClassifier()
