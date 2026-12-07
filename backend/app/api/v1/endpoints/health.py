import time
from fastapi import APIRouter
import cv2
import numpy as np

router = APIRouter()
start_time = time.time()


@router.get("/health")
def get_health():
    return {
        "status": "healthy",
        "service": "FruitVision AI Backend",
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "uptime_seconds": round(time.time() - start_time, 1),
        "engine": "OpenCV / Pillow / NumPy Real DIP Engine"
    }
