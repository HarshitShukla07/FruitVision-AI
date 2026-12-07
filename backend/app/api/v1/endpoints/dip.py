import time
import json
import uuid
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.session import get_db
from backend.app.db.models import AnalysisRecord
from backend.app.schemas.dip import DIPOperationParams, DIPProcessResponse
from backend.app.services.dip_service import DIPService

router = APIRouter()


@router.get("/operations")
def list_supported_operations():
    """
    Returns the comprehensive suite of supported Digital Image Processing operations
    with default parameter configurations and documentation.
    """
    return {
        "operations": [
            {
                "id": "grayscale",
                "name": "Grayscale Conversion",
                "description": "Transforms RGB chromatic image into 8-bit luminance representation (ITU-R BT.601 / BT.709).",
                "category": "Color Space",
                "params": [
                    {"name": "grayscale_mode", "type": "select", "options": ["standard", "luminosity", "desaturate"], "default": "standard"}
                ]
            },
            {
                "id": "rgb_channels",
                "name": "RGB Channel Decomposition",
                "description": "Isolates or compares discrete Red, Green, or Blue spectral bands to study fruit skin ripeness and pigmentation.",
                "category": "Color Space",
                "params": [
                    {"name": "isolated_channel", "type": "select", "options": ["red", "green", "blue", "all_split"], "default": "red"}
                ]
            },
            {
                "id": "gaussian_blur",
                "name": "Gaussian Spatial Smoothing",
                "description": "Applies 2D Gaussian convolution kernel to suppress high-frequency sensor noise while preserving macroscopic fruit curvature.",
                "category": "Spatial Filtering",
                "params": [
                    {"name": "gaussian_kernel_size", "type": "slider", "min": 3, "max": 31, "step": 2, "default": 5},
                    {"name": "gaussian_sigma", "type": "slider", "min": 0.1, "max": 10.0, "step": 0.1, "default": 1.5}
                ]
            },
            {
                "id": "median_filter",
                "name": "Median Non-Linear Filtering",
                "description": "Replaces pixel intensities with neighborhood median values to eliminate impulsive salt-and-pepper artifacts and blemish noise.",
                "category": "Spatial Filtering",
                "params": [
                    {"name": "median_kernel_size", "type": "slider", "min": 3, "max": 25, "step": 2, "default": 5}
                ]
            },
            {
                "id": "histogram_equalization",
                "name": "Histogram Equalization & CLAHE",
                "description": "Flattens cumulative distribution function across luminance channel (Y in YCrCb) to enhance low-contrast fruit textures.",
                "category": "Enhancement",
                "params": [
                    {"name": "hist_method", "type": "select", "options": ["clahe", "global"], "default": "clahe"},
                    {"name": "clahe_clip_limit", "type": "slider", "min": 1.0, "max": 8.0, "step": 0.5, "default": 2.5},
                    {"name": "clahe_grid_size", "type": "slider", "min": 4, "max": 16, "step": 2, "default": 8}
                ]
            },
            {
                "id": "contrast_enhancement",
                "name": "Linear Contrast & Gamma Correction",
                "description": "Adjusts dynamic range via affine mapping (alpha * I + beta) and non-linear power-law gamma curves (I^(1/gamma)).",
                "category": "Enhancement",
                "params": [
                    {"name": "contrast_alpha", "type": "slider", "min": 0.5, "max": 2.5, "step": 0.1, "default": 1.2},
                    {"name": "brightness_beta", "type": "slider", "min": -80, "max": 80, "step": 5, "default": 10},
                    {"name": "gamma", "type": "slider", "min": 0.2, "max": 2.5, "step": 0.1, "default": 1.0}
                ]
            },
            {
                "id": "thresholding",
                "name": "Binarization & Thresholding",
                "description": "Segments fruit from background via Otsu's intra-class variance minimization or local adaptive window statistics.",
                "category": "Segmentation",
                "params": [
                    {"name": "threshold_type", "type": "select", "options": ["otsu", "binary", "binary_inv", "adaptive_gaussian", "adaptive_mean"], "default": "otsu"},
                    {"name": "threshold_val", "type": "slider", "min": 0, "max": 255, "step": 1, "default": 127},
                    {"name": "threshold_max_val", "type": "slider", "min": 128, "max": 255, "step": 1, "default": 255},
                    {"name": "adaptive_block_size", "type": "slider", "min": 3, "max": 31, "step": 2, "default": 11}
                ]
            },
            {
                "id": "canny_edge",
                "name": "Canny Edge Detection",
                "description": "Multi-stage edge detector computing directional gradients, non-maximum suppression, and hysteresis thresholding.",
                "category": "Feature Extraction",
                "params": [
                    {"name": "canny_thresh1", "type": "slider", "min": 10, "max": 200, "step": 5, "default": 80},
                    {"name": "canny_thresh2", "type": "slider", "min": 20, "max": 250, "step": 5, "default": 160},
                    {"name": "canny_aperture", "type": "select", "options": [3, 5, 7], "default": 3},
                    {"name": "canny_l2_gradient", "type": "boolean", "default": False}
                ]
            },
            {
                "id": "sobel_edge",
                "name": "Sobel Gradient Edge Detection",
                "description": "Computes directional first-order spatial derivatives Gx, Gy, and gradient magnitude to highlight fruit contours.",
                "category": "Feature Extraction",
                "params": [
                    {"name": "sobel_direction", "type": "select", "options": ["magnitude", "x", "y"], "default": "magnitude"},
                    {"name": "sobel_ksize", "type": "select", "options": [3, 5], "default": 3},
                    {"name": "sobel_threshold", "type": "slider", "min": 0, "max": 200, "step": 5, "default": 40}
                ]
            },
            {
                "id": "rgb_to_hsv",
                "name": "HSV Cylindrical Transformation",
                "description": "Projects RGB space into Hue, Saturation, and Value components, decoupling chromatic purity from illumination.",
                "category": "Color Space",
                "params": [
                    {"name": "hsv_component", "type": "select", "options": ["full", "hue", "saturation", "value"], "default": "full"}
                ]
            },
            {
                "id": "segmentation",
                "name": "Fruit Morphological Segmentation",
                "description": "Extracts cohesive fruit silhouette using thresholding and morphological operations (opening, closing, erosion, dilation, gradient).",
                "category": "Segmentation",
                "params": [
                    {"name": "seg_method", "type": "select", "options": ["otsu_morphology", "manual_threshold", "color_range_hsv"], "default": "otsu_morphology"},
                    {"name": "morph_mode", "type": "select", "options": ["opening_closing", "opening", "closing", "erosion", "dilation", "gradient"], "default": "opening_closing"},
                    {"name": "morph_kernel_size", "type": "slider", "min": 3, "max": 15, "step": 2, "default": 5},
                    {"name": "seg_threshold", "type": "slider", "min": 0, "max": 255, "step": 1, "default": 140},
                    {"name": "hsv_lower_h", "type": "slider", "min": 0, "max": 180, "step": 5, "default": 0},
                    {"name": "hsv_upper_h", "type": "slider", "min": 0, "max": 180, "step": 5, "default": 180}
                ]
            }
        ]
    }


@router.post("/process", response_model=DIPProcessResponse)
async def process_image(
    file: UploadFile = File(...),
    operation: str = Form("grayscale"),
    parameters_json: str = Form("{}"),
    fruit_name: Optional[str] = Form("Unknown Fruit"),
    fruit_variety: Optional[str] = Form(""),
    notes: Optional[str] = Form(""),
    db: Session = Depends(get_db)
):
    """
    Primary endpoint for fruit image processing.
    Executes actual OpenCV algorithm, saves output, records metrics in SQLite,
    and returns analytical image stats + histograms.
    """
    # 1. Validate file extension
    ext = Path(file.filename or "upload.jpg").suffix.lower() or ".jpg"
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format: {ext}. Allowed formats: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )

    # 2. Read file contents and check size
    contents = await file.read()
    file_size_kb = len(contents) / 1024.0
    if len(contents) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_FILE_SIZE_MB}MB."
        )

    # 3. Decode image with OpenCV
    nparr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to decode image. Please ensure the file is a valid image."
        )

    # 4. Parse parameters
    try:
        parsed_dict = json.loads(parameters_json)
        params = DIPOperationParams(**parsed_dict)
    except Exception:
        params = DIPOperationParams()

    # 5. Measure execution time and perform DIP operation
    t0 = time.time()
    out_bgr, is_edge_map, seg_mask, applied_params = DIPService.process_operation(
        image_bgr=image_bgr,
        operation=operation,
        params=params
    )
    exec_time_ms = round((time.time() - t0) * 1000.0, 2)

    # 6. Compute real statistics & original + processed histograms
    orig_stats = DIPService.compute_statistics(image_bgr)
    proc_stats = DIPService.compute_statistics(out_bgr, is_edge_map=is_edge_map, mask=seg_mask)
    original_histogram = DIPService.compute_histogram(image_bgr)
    histogram = DIPService.compute_histogram(out_bgr)

    # 7. Persist original and processed image files
    record_id = str(uuid.uuid4())
    safe_op = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in operation)
    orig_filename = f"{record_id}_orig{ext}"
    proc_filename = f"{record_id}_proc_{safe_op}.jpg"

    orig_path = settings.UPLOAD_DIR / orig_filename
    proc_path = settings.PROCESSED_DIR / proc_filename

    with open(orig_path, "wb") as f:
        f.write(contents)

    cv2.imwrite(str(proc_path), out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    orig_url = f"/api/v1/dip/files/uploads/{orig_filename}"
    proc_url = f"/api/v1/dip/files/processed/{proc_filename}"
    download_url = f"/api/v1/dip/download/{proc_filename}"

    # 8. Store analysis record in SQLite
    db_record = AnalysisRecord(
        id=record_id,
        original_filename=file.filename or orig_filename,
        fruit_name=fruit_name or "Unknown Fruit",
        fruit_variety=fruit_variety or "",
        operation_type=operation,
        parameters=applied_params,
        original_file_path=str(orig_path),
        processed_file_path=str(proc_path),
        original_url=orig_url,
        processed_url=proc_url,
        image_width=orig_stats.width,
        image_height=orig_stats.height,
        file_size_kb=round(file_size_kb, 1),
        execution_time_ms=exec_time_ms,
        mean_r=proc_stats.mean_rgb[0],
        mean_g=proc_stats.mean_rgb[1],
        mean_b=proc_stats.mean_rgb[2],
        mean_luminance=proc_stats.brightness_perceived,
        contrast_score=proc_stats.contrast_michelson,
        edge_pixel_ratio=proc_stats.edge_pixel_density,
        segmented_area_ratio=proc_stats.segmented_coverage_percent,
        histogram_data=histogram.model_dump(),
        notes=notes or "",
        status="completed"
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)

    return DIPProcessResponse(
        record_id=record_id,
        operation=operation,
        original_url=orig_url,
        processed_url=proc_url,
        download_url=download_url,
        execution_time_ms=exec_time_ms,
        original_stats=orig_stats,
        processed_stats=proc_stats,
        parameters_applied=applied_params,
        original_histogram=original_histogram,
        histogram=histogram,
        fruit_name=fruit_name,
        notes=notes,
        timestamp=db_record.created_at.isoformat()
    )


@router.post("/pipeline", response_model=DIPProcessResponse)
async def process_pipeline(
    file: UploadFile = File(...),
    steps_json: str = Form("[]"),
    fruit_name: Optional[str] = Form("Unknown Fruit"),
    notes: Optional[str] = Form(""),
    noise_type: Optional[str] = Form("none"),
    noise_amount: Optional[float] = Form(15.0),
    db: Session = Depends(get_db)
):
    """
    Executes a sequential multi-step DIP pipeline on the uploaded image.
    """
    ext = Path(file.filename or "upload.jpg").suffix.lower() or ".jpg"
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format: {ext}. Allowed formats: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )

    contents = await file.read()
    file_size_kb = len(contents) / 1024.0
    if len(contents) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_FILE_SIZE_MB}MB."
        )

    nparr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to decode image. Please ensure the file is a valid image."
        )

    try:
        steps = json.loads(steps_json)
        if not isinstance(steps, list) or len(steps) == 0:
            raise ValueError("steps_json must be a non-empty JSON array")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid steps_json payload: {exc}"
        )

    t0 = time.time()
    current_bgr = image_bgr.copy()
    if noise_type and noise_type != "none":
        current_bgr = DIPService.add_noise(current_bgr, noise_type, float(noise_amount or 15.0))

    steps_executed = []
    last_edge_map = False
    last_mask = None

    for idx, step in enumerate(steps, start=1):
        op = str(step.get("operation", "grayscale")).strip()
        raw_params = step.get("parameters") or {}
        try:
            params = DIPOperationParams(**raw_params)
        except Exception:
            params = DIPOperationParams()

        step_t0 = time.time()
        current_bgr, is_edge_map, seg_mask, applied = DIPService.process_operation(
            image_bgr=current_bgr,
            operation=op,
            params=params
        )
        step_ms = round((time.time() - step_t0) * 1000.0, 2)
        last_edge_map = is_edge_map
        last_mask = seg_mask
        steps_executed.append({
            "step": idx,
            "operation": op,
            "execution_time_ms": step_ms,
            "parameters_applied": applied,
        })

    exec_time_ms = round((time.time() - t0) * 1000.0, 2)

    orig_stats = DIPService.compute_statistics(image_bgr)
    proc_stats = DIPService.compute_statistics(current_bgr, is_edge_map=last_edge_map, mask=last_mask)
    original_histogram = DIPService.compute_histogram(image_bgr)
    histogram = DIPService.compute_histogram(current_bgr)

    record_id = str(uuid.uuid4())
    orig_filename = f"{record_id}_orig{ext}"
    proc_filename = f"{record_id}_proc_pipeline.jpg"
    orig_path = settings.UPLOAD_DIR / orig_filename
    proc_path = settings.PROCESSED_DIR / proc_filename

    with open(orig_path, "wb") as f:
        f.write(contents)

    cv2.imwrite(str(proc_path), current_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    orig_url = f"/api/v1/dip/files/uploads/{orig_filename}"
    proc_url = f"/api/v1/dip/files/processed/{proc_filename}"
    download_url = f"/api/v1/dip/download/{proc_filename}"
    pipeline_summary = " -> ".join(s["operation"] for s in steps_executed)

    db_record = AnalysisRecord(
        id=record_id,
        original_filename=file.filename or orig_filename,
        fruit_name=fruit_name or "Unknown Fruit",
        fruit_variety="",
        operation_type="pipeline",
        parameters={"pipeline": pipeline_summary, "steps": steps_executed},
        original_file_path=str(orig_path),
        processed_file_path=str(proc_path),
        original_url=orig_url,
        processed_url=proc_url,
        image_width=orig_stats.width,
        image_height=orig_stats.height,
        file_size_kb=round(file_size_kb, 1),
        execution_time_ms=exec_time_ms,
        mean_r=proc_stats.mean_rgb[0],
        mean_g=proc_stats.mean_rgb[1],
        mean_b=proc_stats.mean_rgb[2],
        mean_luminance=proc_stats.brightness_perceived,
        contrast_score=proc_stats.contrast_michelson,
        edge_pixel_ratio=proc_stats.edge_pixel_density,
        segmented_area_ratio=proc_stats.segmented_coverage_percent,
        histogram_data=histogram.model_dump(),
        notes=notes or f"Pipeline: {pipeline_summary}",
        status="completed"
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)

    return DIPProcessResponse(
        record_id=record_id,
        operation="pipeline",
        original_url=orig_url,
        processed_url=proc_url,
        download_url=download_url,
        execution_time_ms=exec_time_ms,
        original_stats=orig_stats,
        processed_stats=proc_stats,
        parameters_applied={"pipeline": pipeline_summary},
        original_histogram=original_histogram,
        histogram=histogram,
        steps_executed=steps_executed,
        fruit_name=fruit_name,
        notes=db_record.notes,
        timestamp=db_record.created_at.isoformat()
    )


@router.get("/files/{category}/{filename}")
def serve_file(category: str, filename: str):
    """Streams uploaded or processed image files (confined to storage directory)."""
    safe_name = Path(filename).name
    if category == "uploads":
        file_path = settings.UPLOAD_DIR / safe_name
    elif category == "processed":
        file_path = settings.PROCESSED_DIR / safe_name
    else:
        raise HTTPException(status_code=400, detail="Invalid file category")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested image not found")

    return FileResponse(file_path)


@router.get("/download/{filename}")
def download_processed_file(filename: str):
    """Direct attachment download endpoint for processed fruit images."""
    safe_name = Path(filename).name
    file_path = settings.PROCESSED_DIR / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        file_path,
        media_type="image/jpeg",
        filename=f"fruitvision_{safe_name}"
    )

