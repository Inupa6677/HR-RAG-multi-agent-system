# HR Policy RAG API - Backend

Production-ready FastAPI backend for HR Policy question-answering using RAG (Retrieval-Augmented Generation).

## 🏗️ Architecture

```
backend/
├── main.py              # Application entry point
├── config.py            # Configuration and settings
├── models.py            # Pydantic request/response models
├── routers/             # API endpoints
│   ├── query.py         # RAG query endpoints
│   └── system.py        # Health check, info endpoints
└── services/            # Business logic
    └── rag_service.py   # RAG workflow integration
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install backend requirements (if needed)
pip install -r backend/requirements.txt
```

### 2. Start the Server

```bash
# From project root
python -m backend.main

# Or with uvicorn directly
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## 📡 API Endpoints

### Query Endpoints

#### `POST /api/query`
Query the RAG system with an HR policy question.

**Request:**
```json
{
  "question": "How many days of annual leave do employees get?"
}
```

**Response:**
```json
{
  "answer": "Employees receive 20 days of annual leave per year.",
  "confidence": 0.95,
  "citations": [
    {
      "section": "Annual Leave Policy",
      "policy_id": "POL-001",
      "source": "HR_Manual.pdf",
      "relevance_score": 0.92
    }
  ],
  "workflow_path": "route_query → retrieve_docs → validate_answer"
}
```

### System Endpoints

#### `GET /`
API information and usage guide

#### `GET /health`
Health check - verify system status

**Response:**
```json
{
  "status": "healthy",
  "version": "2.0.0",
  "rag_system": "operational",
  "vector_store": "available"
}
```

## 🔧 Configuration

All settings are in `config.py`:

- **API Settings**: Port, host, CORS origins
- **RAG Settings**: Retrieval limits, confidence thresholds
- **Azure OpenAI**: API keys, endpoints (from .env)
- **Paths**: Project directories, vector store location

## 🧪 Testing

```bash
# Test the API manually
curl -X POST "http://localhost:8000/api/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the work from home policy?"}'

# Or use the interactive docs
# Visit http://localhost:8000/docs
```

## 📦 Project Structure

- **main.py**: FastAPI app initialization, middleware, exception handlers
- **config.py**: Centralized configuration management
- **models.py**: Pydantic models for type safety and validation
- **routers/**: Endpoint definitions organized by domain
- **services/**: Business logic separate from API layer

## 🔐 Environment Variables

Required in `.env` file (parent directory):

```env
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

## 🚀 Production Deployment

For production deployment:

1. Set `reload=False` in uvicorn config
2. Use a production ASGI server (gunicorn + uvicorn workers)
3. Add rate limiting middleware
4. Implement proper logging (structured JSON logs)
5. Add authentication/authorization if needed
6. Use environment-specific configs

## 📝 Adding New Features

### Adding a New Endpoint

1. Create route function in appropriate router file
2. Define request/response models in `models.py`
3. Add business logic in `services/`
4. Include router in `main.py`

### Example:

```python
# In routers/query.py
@router.post("/api/batch-query")
async def batch_query(request: BatchQueryRequest):
    # Implementation
    pass
```

## 🐛 Troubleshooting

### RAG system not loading
- Ensure `src/langgraph_rag.py` exists
- Check working directory is set correctly
- Verify FAISS index exists in `faiss_db/`

### CORS errors
- Update `CORS_ORIGINS` in `config.py`
- Check React app is running on allowed origin

### Import errors
- Activate virtual environment
- Install all dependencies
- Check Python path configuration

## 📚 Learn More

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Pydantic Models](https://docs.pydantic.dev/)
- [Uvicorn ASGI Server](https://www.uvicorn.org/)
