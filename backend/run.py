import os
import sys
from pathlib import Path
import uvicorn

# Ensure project root is on sys.path whether invoked via `python backend/run.py`
# or `cd backend && python run.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    print(f"Starting FruitVision FastAPI server on http://{host}:{port} ...")
    uvicorn.run("backend.app.main:app", host=host, port=port, reload=False, log_level="info")

