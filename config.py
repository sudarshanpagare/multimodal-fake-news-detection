import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory of the workspace
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from the root .env
env_path = BASE_DIR / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

# Server Settings
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
DEBUG = os.getenv("DEBUG", "True").lower() == "true"

# Database Settings
_env_db_path = os.getenv("DATABASE_PATH")
if _env_db_path:
    _p = Path(_env_db_path)
    DATABASE_PATH = _p if _p.is_absolute() else BASE_DIR / _p
else:
    DATABASE_PATH = BASE_DIR / "backend" / "database" / "fake_news.db"
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

# Model Settings
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / "backend" / "models" / "weights"))
TEXT_MODEL_NAME = os.getenv("TEXT_MODEL_NAME", "distilbert-base-uncased")
SENTIMENT_MODEL_NAME = os.getenv("SENTIMENT_MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english")
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
BLIP_MODEL_NAME = os.getenv("BLIP_MODEL_NAME", "Salesforce/blip-image-captioning-base")

# Hindi / Translation Settings
TRANSLATION_PROVIDER = os.getenv("TRANSLATION_PROVIDER", "google_free")  # google_free, google_api, none

# External API Keys (optional)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID", "")
SERP_API_KEY = os.getenv("SERP_API_KEY", "")

# Multi-Agent Orchestrator Settings
MAX_AGENT_RETRIES = int(os.getenv("MAX_AGENT_RETRIES", "2"))
AGENT_TIMEOUT_SECONDS = int(os.getenv("AGENT_TIMEOUT_SECONDS", "120"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Upload Settings
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
UPLOAD_MAX_SIZE_MB = MAX_UPLOAD_SIZE_MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

# Ensure required directories exist
Path(MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)
(BASE_DIR / "backend" / "uploads").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "backend" / "logs").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "docs").mkdir(parents=True, exist_ok=True)
