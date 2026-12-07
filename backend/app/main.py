from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.db.session import engine, Base
from backend.app.api.v1.api import api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure database tables exist on startup
    Base.metadata.create_all(bind=engine)
    print(f"[{settings.APP_NAME}] Database tables verified. Storage directories initialized.")
    yield
    print(f"[{settings.APP_NAME}] Backend service stopping.")


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "FruitVision AI Backend - Professional Digital Image Processing API with OpenCV, "
        "NumPy, Pillow, and prepared integration interface for TensorFlow/Keras fruit classification."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Configure CORS (no cookies/credentials used; wildcard origin ensures seamless
# localhost:3000 <-> 127.0.0.1:8000 fetches and crossOrigin="anonymous" Pixel Inspector reads)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    print(f"Error processing {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server processing error", "error_type": type(exc).__name__, "message": str(exc)}
    )

# Mount API routers (under /api/v1, /v1, and /api for full compatibility)
app.include_router(api_router, prefix=settings.API_V1_STR)
app.include_router(api_router, prefix="/v1")
app.include_router(api_router, prefix="/api")
app.include_router(api_router, prefix="")


@app.get("/")
def root_index():
    return {
        "app": settings.APP_NAME,
        "status": "online",
        "documentation": "/docs",
        "health_check": f"{settings.API_V1_STR}/health",
        "dip_operations": f"{settings.API_V1_STR}/dip/operations",
        "model_status": f"{settings.API_V1_STR}/model/status"
    }
