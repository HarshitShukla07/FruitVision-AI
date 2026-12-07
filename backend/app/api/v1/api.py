from fastapi import APIRouter
from backend.app.api.v1.endpoints import health, dip, history, analytics, model

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])
api_router.include_router(dip.router, prefix="/dip", tags=["DIP Operations"])
api_router.include_router(history.router, prefix="/history", tags=["Analysis History"])
api_router.include_router(analytics.router, prefix="/analytics", tags=["Analytics"])
api_router.include_router(model.router, prefix="/model", tags=["Model Information"])
