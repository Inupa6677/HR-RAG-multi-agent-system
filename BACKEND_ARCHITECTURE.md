# 🏗️ Production Backend Architecture Guide

## ✅ **WHAT WE BUILT**

We've created a **production-ready FastAPI backend** with proper architecture following industry best practices.

---

## 📁 **PROJECT STRUCTURE**

```
RAG Practice/
├── backend/                          # Production Backend (NEW)
│   ├── __init__.py                  # Package initialization
│   ├── main.py                      # FastAPI app entry point ⭐
│   ├── config.py                    # Centralized configuration
│   ├── models.py                    # Pydantic request/response models
│   ├── requirements.txt             # Backend dependencies
│   ├── README.md                    # Backend documentation
│   ├── routers/                     # API endpoints (modular)
│   │   ├── __init__.py
│   │   ├── query.py                 # RAG query endpoints
│   │   └── system.py                # Health check, info endpoints
│   └── services/                    # Business logic layer
│       ├── __init__.py
│       └── rag_service.py           # RAG workflow integration
│
├── frontend/                         # React Application
│   └── src/components/
│       └── ChatContainer.jsx        # Updated to use /api/query
│
├── src/                             # RAG Implementation
│   └── langgraph_rag.py             # Core RAG workflow
│
├── faiss_db/                        # Vector store
├── data/                            # HR policy documents
└── simple_api.py                    # Old simple version (can keep as reference)
```

---

## 🎯 **WHY THIS ARCHITECTURE?**

### **1. Separation of Concerns**
- **Routers**: Handle HTTP requests/responses
- **Services**: Contain business logic
- **Models**: Define data structures
- **Config**: Centralize settings

### **2. Scalability**
- Easy to add new endpoints
- New features don't break existing code
- Each module has single responsibility

### **3. Maintainability**
- Clear structure anyone can understand
- Easy to test individual components
- Documentation built-in

### **4. Production-Ready**
- Proper error handling
- Logging throughout
- Type safety with Pydantic
- Auto-generated API docs

---

## 🔌 **API ENDPOINTS EXPLAINED**

### **1. POST /api/query** (Main Endpoint)

**Purpose**: Query the RAG system with HR policy questions

**Request:**
```json
{
  "question": "How many days of annual leave?"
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

**Why `/api/query` instead of `/query`?**
- Industry standard: APIs use `/api` prefix
- Versioning ready: Can add `/api/v2` later
- Clear separation from system endpoints

---

### **2. GET /** (Root Endpoint)

**Purpose**: API information and quick start guide

**Response:**
```json
{
  "message": "HR Policy RAG API",
  "version": "2.0.0",
  "docs": "/docs",
  "health": "/health",
  "usage": {
    "endpoint": "POST /api/query",
    "payload": {"question": "your question here"}
  },
  "timestamp": "2026-01-27T10:30:00"
}
```

**Why this endpoint?**
- Helps developers discover the API
- Quick reference without reading docs
- Verifies API is running

---

### **3. GET /health** (Health Check)

**Purpose**: Monitor system status

**Response:**
```json
{
  "status": "healthy",
  "version": "2.0.0",
  "rag_system": "operational",
  "vector_store": "available"
}
```

**Why this endpoint?**
- Required for production monitoring
- Load balancers check this
- DevOps teams need it
- Quickly identify system issues

---

## 🧩 **COMPONENT BREAKDOWN**

### **main.py** - Application Entry Point

```python
# What it does:
1. Creates FastAPI application
2. Configures CORS for React frontend
3. Registers routers (plugs in endpoints)
4. Sets up global exception handling
5. Adds startup/shutdown events
6. Starts uvicorn server
```

**Key Features:**
- ✅ Auto-reload on code changes (development)
- ✅ Interactive API docs at `/docs`
- ✅ Global error handling
- ✅ Structured logging

---

### **config.py** - Configuration Management

```python
# Centralizes all settings:
- API configuration (host, port, version)
- CORS allowed origins
- Azure OpenAI credentials (from .env)
- RAG system parameters
- File paths
- Logging settings
```

**Why separate config?**
- ✅ Change settings in one place
- ✅ Environment-specific configs (dev/prod)
- ✅ Security: Keep secrets in .env
- ✅ Easy to maintain

---

### **models.py** - Data Validation

```python
# Pydantic models for:
1. QueryRequest - Validates user input
2. QueryResponse - Structures API responses
3. Citation - Citation data structure
4. HealthResponse - Health check format
5. ErrorResponse - Standard error format
```

**Benefits:**
- ✅ **Type safety**: Catch errors before runtime
- ✅ **Auto validation**: Reject invalid requests
- ✅ **Auto documentation**: Swagger docs generated
- ✅ **IDE support**: Autocomplete, type hints

**Example:**
```python
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    
# Automatically rejects:
# - Empty questions
# - Questions > 500 characters
# - Non-string values
```

---

### **routers/query.py** - Query Endpoints

```python
# Handles RAG query logic:
1. Receives POST /api/query request
2. Validates question (using Pydantic)
3. Calls RAGService.query()
4. Transforms result to QueryResponse
5. Returns JSON to client
6. Catches and handles errors
```

**Why separate router?**
- ✅ Clean separation of endpoints
- ✅ Easy to add more query features
- ✅ Can be tested independently
- ✅ Clear responsibilities

---

### **routers/system.py** - System Endpoints

```python
# Handles system-level operations:
1. GET / - API information
2. GET /health - Health check
# Future: stats, monitoring, etc.
```

**Why separate from query router?**
- ✅ Different concerns (system vs business logic)
- ✅ Can be secured differently
- ✅ Clear organization

---

### **services/rag_service.py** - Business Logic

```python
# RAGService class:
1. Initializes RAG system on startup
2. Sets up Python paths for imports
3. Loads langgraph_rag module
4. Provides query() method
5. Handles errors gracefully
6. Provides health_check() method
```

**Key Responsibilities:**
- ✅ **Abstraction**: Hides RAG complexity from routers
- ✅ **Error handling**: Catches RAG system errors
- ✅ **Logging**: Tracks operations
- ✅ **Validation**: Ensures result structure

**Example Flow:**
```
Router → RAGService.query() → langgraph_rag.ask_question() → Return
```

**Why Service Layer?**
- ✅ Routers stay thin (just HTTP handling)
- ✅ Business logic can be tested without HTTP
- ✅ Can be reused by other components
- ✅ Easy to swap implementations

---

## 🔄 **REQUEST FLOW**

```
1. User asks question in React UI
   ↓
2. ChatContainer.jsx sends POST to /api/query
   ↓
3. FastAPI receives request
   ↓
4. Pydantic validates QueryRequest model
   ↓
5. Router calls RAGService.query(question)
   ↓
6. RAGService calls langgraph_rag.ask_question()
   ↓
7. LangGraph RAG workflow executes:
   - Routes query type
   - Searches FAISS vector store
   - Generates answer with Azure OpenAI
   - Validates answer
   ↓
8. RAGService returns result to router
   ↓
9. Router transforms to QueryResponse model
   ↓
10. FastAPI sends JSON response
   ↓
11. React UI displays answer with citations
```

---

## 🚀 **HOW TO USE**

### **Start Backend Server**

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Start server
python -m backend.main

# Server runs at: http://127.0.0.1:8000
```

### **Access API Documentation**

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### **Test from Command Line**

```powershell
# Test query endpoint
curl -X POST "http://localhost:8000/api/query" `
     -H "Content-Type: application/json" `
     -d '{"question": "How many days of annual leave?"}'

# Test health endpoint
curl http://localhost:8000/health
```

### **Test from React UI**

1. Start backend: `python -m backend.main`
2. Start React: `cd frontend; npm start`
3. Open browser: http://localhost:3000
4. Ask questions in chat interface

---

## 📈 **ADDING NEW FEATURES**

### **Example: Add Statistics Endpoint**

**Step 1: Define Model** (models.py)
```python
class StatsResponse(BaseModel):
    total_documents: int
    total_queries: int
    avg_confidence: float
```

**Step 2: Add Service Method** (services/rag_service.py)
```python
def get_stats(self) -> Dict[str, Any]:
    # Implement logic
    return {
        "total_documents": 150,
        "total_queries": 1234,
        "avg_confidence": 0.87
    }
```

**Step 3: Add Router Endpoint** (routers/system.py)
```python
@router.get("/stats", response_model=StatsResponse)
async def get_statistics():
    stats = rag_service.get_stats()
    return StatsResponse(**stats)
```

**Done!** Endpoint automatically appears in `/docs`

---

## 🔐 **ENVIRONMENT VARIABLES**

Required in `.env` file (project root):

```env
# Azure OpenAI
AZURE_OPENAI_API_KEY=your_key_here
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

---

## 🐛 **TROUBLESHOOTING**

### **Port 8000 already in use**
```powershell
# Find and kill process
Get-NetTCPConnection -LocalPort 8000 | Select-Object OwningProcess
Stop-Process -Id <process_id> -Force
```

### **RAG system not loading**
- Check `src/langgraph_rag.py` exists
- Verify FAISS index in `faiss_db/`
- Check working directory is project root

### **CORS errors from React**
- Verify `CORS_ORIGINS` in `config.py` includes `http://localhost:3000`
- Restart backend after config changes

### **Import errors**
- Activate virtual environment
- Run from project root: `python -m backend.main`

---

## ✨ **WHAT MAKES THIS PRODUCTION-READY?**

✅ **Modular Architecture**: Easy to extend and maintain  
✅ **Type Safety**: Pydantic models catch errors early  
✅ **Error Handling**: Graceful failures with helpful messages  
✅ **Logging**: Track operations and debug issues  
✅ **Documentation**: Auto-generated, always up-to-date  
✅ **Testing Ready**: Components can be tested independently  
✅ **Scalable**: Add features without breaking existing code  
✅ **Industry Standards**: Follows FastAPI best practices  
✅ **Configuration**: Environment-specific settings  
✅ **CORS**: Proper frontend integration  

---

## 🎓 **KEY CONCEPTS**

### **1. Router Pattern**
Separates endpoints by domain (query, system, etc.)

### **2. Service Layer**
Business logic separate from HTTP handling

### **3. Dependency Injection**
RAGService initialized once, reused everywhere

### **4. Pydantic Validation**
Automatic request/response validation

### **5. Async/Await**
Proper async handling (ready for concurrent requests)

---

## 📚 **NEXT STEPS**

### **Immediate:**
1. ✅ Test the new backend
2. ✅ Verify React app connects
3. ✅ Check API docs at `/docs`

### **Short Term:**
1. Add `/api/stats` endpoint
2. Add `/api/policies` endpoint
3. Implement request logging

### **Long Term:**
1. Add authentication (JWT)
2. Rate limiting middleware
3. Database for query history
4. Caching layer
5. Deployment configuration

---

## 🎉 **SUMMARY**

You now have a **production-ready backend** that:
- ✅ Follows industry best practices
- ✅ Is easy to understand and maintain
- ✅ Can scale with your needs
- ✅ Has built-in documentation
- ✅ Handles errors gracefully
- ✅ Is ready for deployment

The architecture is clean, professional, and ready for new features!
