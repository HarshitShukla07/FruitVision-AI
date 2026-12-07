from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import desc, or_

from backend.app.db.session import get_db
from backend.app.db.models import AnalysisRecord
from backend.app.schemas.history import HistoryListResponse, AnalysisRecordItem

router = APIRouter()


@router.get("", response_model=HistoryListResponse)
def list_history(
    q: Optional[str] = Query(None, description="Search query for fruit name or operation"),
    operation: Optional[str] = Query(None, description="Filter by DIP operation"),
    fruit: Optional[str] = Query(None, description="Filter by fruit category"),
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Search and filter past DIP operations stored in SQLite database.
    """
    query = db.query(AnalysisRecord)

    if q:
        search_filter = or_(
            AnalysisRecord.fruit_name.ilike(f"%{q}%"),
            AnalysisRecord.operation_type.ilike(f"%{q}%"),
            AnalysisRecord.original_filename.ilike(f"%{q}%")
        )
        query = query.filter(search_filter)

    if operation and operation != "all":
        query = query.filter(AnalysisRecord.operation_type == operation)

    if fruit and fruit != "all":
        query = query.filter(AnalysisRecord.fruit_name.ilike(f"%{fruit}%"))

    total = query.count()
    records = (
        query.order_by(desc(AnalysisRecord.created_at))
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    items = [
        AnalysisRecordItem(
            id=r.id,
            original_filename=r.original_filename,
            fruit_name=r.fruit_name,
            fruit_variety=r.fruit_variety,
            operation_type=r.operation_type,
            parameters=r.parameters or {},
            original_url=r.original_url,
            processed_url=r.processed_url,
            image_width=r.image_width,
            image_height=r.image_height,
            file_size_kb=r.file_size_kb,
            execution_time_ms=r.execution_time_ms,
            mean_r=r.mean_r,
            mean_g=r.mean_g,
            mean_b=r.mean_b,
            mean_luminance=r.mean_luminance,
            contrast_score=r.contrast_score,
            segmented_area_ratio=r.segmented_area_ratio,
            notes=r.notes,
            status=r.status,
            created_at=r.created_at.isoformat() if r.created_at else ""
        )
        for r in records
    ]

    return HistoryListResponse(
        total_count=total,
        page=page,
        page_size=page_size,
        records=items
    )


@router.get("/{record_id}")
def get_record_details(record_id: str, db: Session = Depends(get_db)):
    """Retrieve complete metadata and histogram data for a specific analysis record."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found")

    # Path.name safely handles both Windows backslashes and POSIX slashes
    proc_basename = Path(record.processed_file_path).name if record.processed_file_path else ""

    return {
        "id": record.id,
        "original_filename": record.original_filename,
        "fruit_name": record.fruit_name,
        "fruit_variety": record.fruit_variety,
        "operation_type": record.operation_type,
        "parameters": record.parameters,
        "original_url": record.original_url,
        "processed_url": record.processed_url,
        "download_url": f"/api/v1/dip/download/{proc_basename}" if proc_basename else record.processed_url,
        "image_width": record.image_width,
        "image_height": record.image_height,
        "file_size_kb": record.file_size_kb,
        "execution_time_ms": record.execution_time_ms,
        "mean_r": record.mean_r,
        "mean_g": record.mean_g,
        "mean_b": record.mean_b,
        "mean_luminance": record.mean_luminance,
        "contrast_score": record.contrast_score,
        "segmented_area_ratio": record.segmented_area_ratio,
        "edge_pixel_density": record.edge_pixel_ratio,
        "histogram_data": record.histogram_data,
        "notes": record.notes,
        "status": record.status,
        "created_at": record.created_at.isoformat() if record.created_at else ""
    }


@router.delete("/{record_id}")
def delete_record(record_id: str, db: Session = Depends(get_db)):
    """Delete an analysis record from SQLite."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found")

    db.delete(record)
    db.commit()
    return {"message": "Record deleted successfully", "id": record_id}


@router.delete("/actions/clear")
def clear_all_history(db: Session = Depends(get_db)):
    """Clears history records in development or testing mode."""
    count = db.query(AnalysisRecord).delete()
    db.commit()
    return {"message": f"Successfully deleted {count} records"}
