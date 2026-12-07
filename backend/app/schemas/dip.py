from typing import Any, Optional
from pydantic import BaseModel, Field


class DIPOperationParams(BaseModel):
    # Grayscale
    grayscale_mode: Optional[str] = "standard"  # standard, luminosity, desaturate
    
    # RGB Channels
    isolated_channel: Optional[str] = "red"  # red, green, blue, all_split
    
    # Gaussian Blur
    gaussian_kernel_size: Optional[int] = Field(default=5, ge=3, le=31)
    gaussian_sigma: Optional[float] = Field(default=1.5, ge=0.1, le=20.0)
    
    # Median Filtering
    median_kernel_size: Optional[int] = Field(default=5, ge=3, le=25)
    
    # Histogram Equalization
    hist_method: Optional[str] = "global"  # global, clahe
    clahe_clip_limit: Optional[float] = Field(default=2.5, ge=1.0, le=10.0)
    clahe_grid_size: Optional[int] = Field(default=8, ge=2, le=32)
    
    # Contrast & Brightness Enhancement
    contrast_alpha: Optional[float] = Field(default=1.2, ge=0.2, le=3.0)
    brightness_beta: Optional[int] = Field(default=10, ge=-100, le=100)
    gamma: Optional[float] = Field(default=1.0, ge=0.1, le=3.0)
    
    # Thresholding
    threshold_type: Optional[str] = "otsu"  # otsu, binary, binary_inv, adaptive_gaussian, adaptive_mean
    threshold_val: Optional[int] = Field(default=127, ge=0, le=255)
    threshold_max_val: Optional[int] = Field(default=255, ge=0, le=255)
    adaptive_block_size: Optional[int] = Field(default=11, ge=3, le=51)
    adaptive_c: Optional[int] = Field(default=2, ge=-20, le=20)
    
    # Canny Edge Detection
    canny_thresh1: Optional[int] = Field(default=80, ge=0, le=255)
    canny_thresh2: Optional[int] = Field(default=160, ge=0, le=255)
    canny_aperture: Optional[int] = Field(default=3, ge=3, le=7)
    canny_l2_gradient: Optional[bool] = False

    # Sobel Edge Detection
    sobel_direction: Optional[str] = "magnitude"  # magnitude, x, y
    sobel_ksize: Optional[int] = Field(default=3, ge=3, le=5)
    sobel_threshold: Optional[int] = Field(default=40, ge=0, le=255)

    # RGB to HSV
    hsv_component: Optional[str] = "full"  # full, hue, saturation, value

    # Fruit Segmentation & Morphology
    seg_method: Optional[str] = "otsu_morphology"  # otsu_morphology, manual_threshold, color_range_hsv
    seg_threshold: Optional[int] = Field(default=140, ge=0, le=255)
    seg_sat_threshold: Optional[int] = Field(default=28, ge=0, le=255)
    morph_mode: Optional[str] = "opening_closing"  # opening_closing, opening, closing, erosion, dilation, gradient
    hsv_lower_h: Optional[int] = Field(default=0, ge=0, le=180)
    hsv_upper_h: Optional[int] = Field(default=180, ge=0, le=180)
    hsv_lower_s: Optional[int] = Field(default=50, ge=0, le=255)
    hsv_upper_s: Optional[int] = Field(default=255, ge=0, le=255)
    hsv_lower_v: Optional[int] = Field(default=50, ge=0, le=255)
    hsv_upper_v: Optional[int] = Field(default=255, ge=0, le=255)
    morph_kernel_size: Optional[int] = Field(default=5, ge=3, le=25)

    # Optional Input Noise (for demonstrating denoising filters)
    noise_type: Optional[str] = "none"  # none, gaussian, salt_pepper
    noise_amount: Optional[float] = Field(default=15.0, ge=0.0, le=100.0)


class HistogramData(BaseModel):
    red: list[int]
    green: list[int]
    blue: list[int]
    gray: list[int]


class ImageStatistics(BaseModel):
    width: int
    height: int
    aspect_ratio: float
    channels: int
    color_space: Optional[str] = "RGB"
    mean_rgb: list[float]
    std_rgb: list[float]
    mean_hsv: list[float]
    contrast_michelson: float
    brightness_perceived: float
    edge_pixel_density: Optional[float] = None
    segmented_coverage_percent: Optional[float] = None
    dominant_color_hex: str


class PipelineStepExecution(BaseModel):
    step: int
    operation: str
    execution_time_ms: float
    parameters_applied: dict[str, Any]


class DIPProcessResponse(BaseModel):
    record_id: str
    operation: str
    original_url: str
    processed_url: str
    download_url: str
    execution_time_ms: float
    original_stats: ImageStatistics
    processed_stats: ImageStatistics
    parameters_applied: dict[str, Any]
    original_histogram: Optional[HistogramData] = None
    histogram: HistogramData
    steps_executed: Optional[list[PipelineStepExecution]] = None
    fruit_name: Optional[str] = "Unknown Fruit"
    notes: Optional[str] = ""
    timestamp: str

