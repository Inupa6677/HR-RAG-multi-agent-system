"""
Backend Configuration
Centralized settings and environment variables
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
FAISS_DB_DIR = BASE_DIR / "faiss_db"
DATA_DIR = BASE_DIR / "data"

# API Settings
API_TITLE = "HR Policy RAG API"
API_DESCRIPTION = "Production-ready API for querying HR policies using RAG"
API_VERSION = "2.0.0"
API_HOST = "127.0.0.1"
API_PORT = 8000

# CORS Settings
CORS_ORIGINS = [
    "http://localhost:3000",  # React development server
    "http://localhost:8501",  # Streamlit (if needed)
]

# Azure OpenAI Settings (from .env)
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")

# RAG Settings
MAX_RETRIEVAL_DOCS = 5
CONFIDENCE_THRESHOLD = 0.6
DEFAULT_TEMPERATURE = 0.3

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
