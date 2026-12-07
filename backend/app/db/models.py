import datetime
import uuid
from sqlalchemy import Column, String, Integer, Float, DateTime, Text, JSON
from backend.app.db.session import Base


class AnalysisRecord(Base):
    __tablename__ = "analysis_records"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    original_filename = Column(String(255), nullable=False)
    fruit_name = Column(String(100), nullable=True, default="Unknown Fruit")
    fruit_variety = Column(String(100), nullable=True, default="")
    operation_type = Column(String(50), nullable=False, index=True)
    parameters = Column(JSON, nullable=True, default=dict)
    
    # File storage paths & URLs
    original_file_path = Column(String(500), nullable=False)
    processed_file_path = Column(String(500), nullable=False)
    original_url = Column(String(500), nullable=False)
    processed_url = Column(String(500), nullable=False)
    
    # Image properties & metrics
    image_width = Column(Integer, nullable=False, default=0)
    image_height = Column(Integer, nullable=False, default=0)
    file_size_kb = Column(Float, nullable=False, default=0.0)
    execution_time_ms = Column(Float, nullable=False, default=0.0)
    
    # Color & feature statistics extracted via DIP
    mean_r = Column(Float, nullable=True)
    mean_g = Column(Float, nullable=True)
    mean_b = Column(Float, nullable=True)
    mean_hue = Column(Float, nullable=True)
    mean_saturation = Column(Float, nullable=True)
    mean_value = Column(Float, nullable=True)
    mean_luminance = Column(Float, nullable=True)
    contrast_score = Column(Float, nullable=True)
    edge_pixel_ratio = Column(Float, nullable=True)
    segmented_area_ratio = Column(Float, nullable=True)
    
    # Metadata & Notes
    histogram_data = Column(JSON, nullable=True)
    color_distribution = Column(JSON, nullable=True)
    notes = Column(Text, nullable=True, default="")
    status = Column(String(20), nullable=False, default="completed")
    created_at = Column(DateTime, default=datetime.datetime.utcnow, index=True)
