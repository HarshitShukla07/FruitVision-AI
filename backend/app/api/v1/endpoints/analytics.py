from typing import Any, Dict
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.db.session import get_db
from backend.app.db.models import AnalysisRecord
from backend.app.schemas.history import AnalyticsSummaryResponse

router = APIRouter()


@router.get("/summary", response_model=AnalyticsSummaryResponse)
def get_analytics_summary(db: Session = Depends(get_db)):
    """
    Computes statistical metrics directly from genuine SQLite records.
    No fabricated or dummy charts.
    """
    total = db.query(func.count(AnalysisRecord.id)).scalar() or 0

    if total == 0:
        return AnalyticsSummaryResponse(
            total_analyses=0,
            unique_fruits_processed=0,
            avg_execution_time_ms=0.0,
            most_used_operation="None yet",
            operation_breakdown=[],
            fruit_distribution=[],
            daily_trend=[],
            color_channel_averages={"mean_r": 0.0, "mean_g": 0.0, "mean_b": 0.0, "mean_luminance": 0.0},
            segmentation_coverage_avg=0.0
        )

    # Average execution time
    avg_exec = db.query(func.avg(AnalysisRecord.execution_time_ms)).scalar() or 0.0

    # Operation breakdown
    op_counts = (
        db.query(AnalysisRecord.operation_type, func.count(AnalysisRecord.id))
        .group_by(AnalysisRecord.operation_type)
        .order_by(func.count(AnalysisRecord.id).desc())
        .all()
    )
    operation_breakdown = [{"name": op, "count": cnt} for op, cnt in op_counts]
    most_used_op = op_counts[0][0] if op_counts else "None"

    # Fruit distribution
    fruit_counts = (
        db.query(AnalysisRecord.fruit_name, func.count(AnalysisRecord.id))
        .group_by(AnalysisRecord.fruit_name)
        .order_by(func.count(AnalysisRecord.id).desc())
        .all()
    )
    fruit_distribution = [{"name": fn or "Unknown", "count": cnt} for fn, cnt in fruit_counts]
    unique_fruits = len([f for f in fruit_counts if f[0] and f[0] != "Unknown Fruit"])

    # Color channel averages
    avg_r = db.query(func.avg(AnalysisRecord.mean_r)).filter(AnalysisRecord.mean_r.isnot(None)).scalar() or 0.0
    avg_g = db.query(func.avg(AnalysisRecord.mean_g)).filter(AnalysisRecord.mean_g.isnot(None)).scalar() or 0.0
    avg_b = db.query(func.avg(AnalysisRecord.mean_b)).filter(AnalysisRecord.mean_b.isnot(None)).scalar() or 0.0
    avg_lum = db.query(func.avg(AnalysisRecord.mean_luminance)).filter(AnalysisRecord.mean_luminance.isnot(None)).scalar() or 0.0

    # Segmentation coverage
    avg_seg = db.query(func.avg(AnalysisRecord.segmented_area_ratio)).filter(AnalysisRecord.segmented_area_ratio.isnot(None)).scalar() or 0.0

    # Recent analysis log for timeline
    recent_records = (
        db.query(AnalysisRecord.created_at, AnalysisRecord.execution_time_ms, AnalysisRecord.operation_type)
        .order_by(AnalysisRecord.created_at.desc())
        .limit(15)
        .all()
    )
    daily_trend = [
        {
            "timestamp": r[0].strftime("%H:%M:%S") if r[0] else "",
            "date": r[0].strftime("%b %d") if r[0] else "",
            "execution_ms": round(r[1], 1) if r[1] else 0.0,
            "operation": r[2]
        }
        for r in reversed(recent_records)
    ]

    return AnalyticsSummaryResponse(
        total_analyses=total,
        unique_fruits_processed=max(unique_fruits, 1 if total > 0 else 0),
        avg_execution_time_ms=round(avg_exec, 2),
        most_used_operation=most_used_op,
        operation_breakdown=operation_breakdown,
        fruit_distribution=fruit_distribution,
        daily_trend=daily_trend,
        color_channel_averages={
            "mean_r": round(avg_r, 1),
            "mean_g": round(avg_g, 1),
            "mean_b": round(avg_b, 1),
            "mean_luminance": round(avg_lum, 1)
        },
        segmentation_coverage_avg=round(avg_seg, 2)
    )
