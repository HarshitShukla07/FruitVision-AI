from typing import Optional, Any
from pydantic import BaseModel


class AnalysisRecordItem(BaseModel):
    id: str
    original_filename: str
    fruit_name: Optional[str]
    fruit_variety: Optional[str]
    operation_type: str
    parameters: dict[str, Any]
    original_url: str
    processed_url: str
    image_width: int
    image_height: int
    file_size_kb: float
    execution_time_ms: float
    mean_r: Optional[float]
    mean_g: Optional[float]
    mean_b: Optional[float]
    mean_luminance: Optional[float]
    contrast_score: Optional[float]
    segmented_area_ratio: Optional[float]
    notes: Optional[str]
    status: str
    created_at: str


class HistoryListResponse(BaseModel):
    total_count: int
    page: int
    page_size: int
    records: list[AnalysisRecordItem]


class AnalyticsSummaryResponse(BaseModel):
    total_analyses: int
    unique_fruits_processed: int
    avg_execution_time_ms: float
    most_used_operation: str
    operation_breakdown: list[dict[str, Any]]
    fruit_distribution: list[dict[str, Any]]
    daily_trend: list[dict[str, Any]]
    color_channel_averages: dict[str, float]
    segmentation_coverage_avg: float
