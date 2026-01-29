# Client-Server Architecture - Developer Guide

## 🏗️ System Overview

```
┌─────────────────────┐
│   React Frontend    │  Port 3000
│   (Client)          │
└──────────┬──────────┘
           │ HTTP POST/GET
           │ (axios)
           ↓
┌─────────────────────┐
│   FastAPI Backend   │  Port 8000
│   (Server)          │
└──────────┬──────────┘
           │
           ↓
┌─────────────────────┐
│   RAG System        │
│   (LangGraph)       │
└──────────┬──────────┘
           │
           ├─→ FAISS (Vector Search)
           └─→ Azure OpenAI (LLM)
```

---

## 📡 API Endpoints

### **1. POST /api/query**
**Purpose**: Main RAG query endpoint  
**Request**:
```json
{
  "question": "How many sick leaves?"
}
```

**Response**:
```json
{
  "answer": "Full answer text...",
  "confidence": 0.94,
  "citations": [
    {
      "section": "Leave Policy",
      "policy_id": "POL-001",
      "source": "HR_Manual.pdf",
      "relevance_score": 0.92
    }
  ],
  "workflow_path": "validate → retrieve → generate → validate → format"
}
```

**Used By**: ChatContainer.jsx (line 26)

---

### **2. GET /health**
**Purpose**: Check if server is running  
**Response**:
```json
{
  "status": "healthy",
  "version": "2.0.0",
  "rag_system": "operational",
  "vector_store": "available"
}
```

**Used By**: Health monitoring, debugging

---

### **3. GET /**
**Purpose**: API information  
**Response**: API docs and usage info

---

## 🔌 Frontend-Backend Connection

### **Frontend (React)**
**Location**: `frontend/src/components/ChatContainer.jsx`

```javascript
// API Configuration
const API_URL = 'http://localhost:8000';

// Send message to backend
const response = await axios.post(`${API_URL}/api/query`, {
  question: userMessage
});

// Receive response
const answer = response.data.answer;
const citations = response.data.citations;
const confidence = response.data.confidence;
```

**Key Libraries**:
- `axios` - HTTP client for API calls
- `useState` - Manage chat messages state
- `useEffect` - Auto-scroll behavior

---

### **Backend (FastAPI)**
**Location**: `backend/routers/query.py`

```python
@router.post("/api/query")
async def query_rag(request: QueryRequest):
    # 1. Validate input (Pydantic)
    # 2. Call RAG service
    result = rag_service.query(request.question)
    
    # 3. Normalize confidence (10-point to 0-1 scale)
    confidence = result['confidence'] / 10.0
    
    # 4. Return response
    return QueryResponse(answer, confidence, citations, workflow)
```

**Key Components**:
- `Pydantic models` - Request/response validation
- `RAGService` - Business logic layer
- `LangGraph` - RAG workflow orchestration

---

## 🔄 Request Flow

```
1. User types question in React UI
   ↓
2. ChatContainer.sendMessage() called
   ↓
3. axios.post('http://localhost:8000/api/query', {question})
   ↓
4. FastAPI receives request
   ↓
5. Pydantic validates QueryRequest
   ↓
6. Router → RAGService.query()
   ↓
7. RAGService → langgraph_rag.ask_question()
   ↓
8. LangGraph workflow:
   - Validate input
   - Search FAISS vector store
   - Generate answer with GPT-4o
   - Validate grounding
   - Format output
   ↓
9. Response flows back through layers
   ↓
10. React updates UI with answer + citations
```

---

## 🛡️ CORS Configuration

**Backend** (`backend/config.py`):
```python
CORS_ORIGINS = [
    "http://localhost:3000",  # React dev server
    "http://localhost:8501",  # Streamlit
]
```

**Why needed**: Browsers block cross-origin requests by default. CORS allows React (port 3000) to call backend (port 8000).

---

## 📂 Key Files

### Frontend
- `ChatContainer.jsx` - Main component, API calls
- `MessageBubble.jsx` - Display messages
- `InputBox.jsx` - User input

### Backend
- `backend/main.py` - FastAPI app entry point
- `backend/routers/query.py` - API endpoints
- `backend/services/rag_service.py` - RAG integration
- `backend/models.py` - Pydantic request/response models
- `backend/config.py` - Settings (CORS, ports, etc.)

### RAG System
- `src/langgraph_rag.py` - LangGraph workflow
- `faiss_db/` - Vector store index

---

## 🔧 Configuration

### Environment Variables (`.env`)
```env
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

### Ports
- **Frontend**: 3000 (React dev server)
- **Backend**: 8000 (FastAPI/uvicorn)
- **Streamlit**: 8501 (alternative UI)

---

## 🚀 Start Commands

```bash
# Backend (Terminal 1)
python -m backend.main

# Frontend (Terminal 2)
cd frontend
npm start
```

---

## 🐛 Debugging

### Check Backend Health
```bash
curl http://localhost:8000/health
```

### Test API Directly
```bash
curl -X POST "http://localhost:8000/api/query" \
     -H "Content-Type: application/json" \
     -d "{\"question\": \"Test question\"}"
```

### View API Docs
http://localhost:8000/docs

---

## 📊 Data Flow Summary

| Step | Component | Action |
|------|-----------|--------|
| 1 | React UI | User types question |
| 2 | axios | HTTP POST to /api/query |
| 3 | FastAPI | Validate request |
| 4 | RAGService | Process query |
| 5 | LangGraph | Execute workflow |
| 6 | FAISS | Search vectors |
| 7 | Azure OpenAI | Generate answer |
| 8 | FastAPI | Format response |
| 9 | axios | Return JSON |
| 10 | React | Display answer |

---

## ✅ Key Takeaways

✅ **Separation**: Frontend (UI) and Backend (logic) are separate  
✅ **Communication**: HTTP REST API (JSON)  
✅ **Validation**: Pydantic ensures type safety  
✅ **CORS**: Configured to allow cross-origin requests  
✅ **Async**: FastAPI handles concurrent requests  
✅ **Modular**: Easy to add new endpoints or features
