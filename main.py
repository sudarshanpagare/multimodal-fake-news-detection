import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles


from backend.config import HOST, PORT, DEBUG
from backend.api.routes import router
from backend.database.connection import init_db
from backend.utils.logger import get_logger

logger = get_logger("main")

# Initialize FastAPI App
app = FastAPI(
    title="Multi-Modal Fake News Sentinel API",
    description="Multi-Modal Fake News Detection using Vision-Language Models with a Multi-Agent System (M.Tech Dissertation - Sudarshan Pagare, PCCOE)",
    version="2.0.0"
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5174",
        "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Image Uploads folder as Static files for Frontend visualization previewing
uploads_dir = Path(__file__).resolve().parent / "uploads"
uploads_dir.mkdir(exist_ok=True, parents=True)
app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")

# Mount evaluation plots directory so /plots/*.png works for the EvaluationPage
plots_dir = Path(__file__).resolve().parent.parent / "datasets" / "processed" / "plots"
plots_dir.mkdir(exist_ok=True, parents=True)
app.mount("/plots", StaticFiles(directory=str(plots_dir)), name="plots")

# Include Router endpoints
app.include_router(router)

@app.on_event("startup")
def startup_event():
    logger.info("Starting up Multimodal Fake News Detection System...")
    # Initialize and seed database
    try:
        init_db()
        logger.info("SQLite Database check complete.")
    except Exception as e:
        logger.critical(f"Critical error initializing database: {e}")
        raise RuntimeError(f"Required database initialization failed: {e}") from e

@app.get("/")
def read_root():
    return {
        "status": "online",
        "system": "Multi-Modal Fake News Detector using VLM with Multi-Agent Blackboard Architecture",
        "version": "2.0.0"
    }

@app.get("/health")
def health_check():
    """Root liveness probe for reverse proxies and orchestrators. Detailed system telemetry is served at /api/health."""
    return {"status": "online"}

if __name__ == "__main__":
    logger.info(f"Launching Uvicorn server at http://{HOST}:{PORT}")
    uvicorn.run("backend.main:app", host=HOST, port=PORT, reload=DEBUG)
