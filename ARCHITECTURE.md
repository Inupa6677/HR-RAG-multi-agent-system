# HR RAG System - Complete Architecture Documentation

> **Project**: HR Policy RAG Multi-Agent System  
> **Version**: 1.0 (Phase 3 Complete)  
> **Date**: January 2026  
> **Purpose**: Learning Agentic AI patterns through hands-on implementation

---

## 📋 Table of Contents

1. [System Overview](#1-system-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Frontend Architecture](#3-frontend-architecture)
4. [Backend Architecture](#4-backend-architecture)
5. [Multi-Agent System](#5-multi-agent-system)
6. [RAG Pipeline (LangGraph)](#6-rag-pipeline-langgraph)
7. [Database Architecture](#7-database-architecture)
8. [Authentication Flow](#8-authentication-flow)
9. [Leave Application Workflow](#9-leave-application-workflow)
10. [Session Management](#10-session-management)
11. [Data Flow Diagrams](#11-data-flow-diagrams)
12. [Technology Stack](#12-technology-stack)
13. [Directory Structure](#13-directory-structure)

---

## 1. System Overview

This system is a **Multi-Agent RAG (Retrieval-Augmented Generation)** application for HR policy queries and leave management. It demonstrates key Agentic AI patterns:

- **Intent Classification**: Routes queries to specialized agents
- **Tool-Enabled Agents**: Agents that use tools (database queries, LLM calls)
- **Multi-Step Conversations**: Stateful interactions for leave applications
- **RAG with Quality Control**: LangGraph workflow with validation loops

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        HR RAG MULTI-AGENT SYSTEM                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐         ┌─────────────────────────────────────────┐   │
│  │   React     │  HTTP   │              FastAPI Backend             │   │
│  │  Frontend   │◄───────►│   (Multi-Agent Router + Services)        │   │
│  │  (Port 3000)│         │              (Port 8000)                 │   │
│  └─────────────┘         └──────────────────┬──────────────────────┘   │
│                                             │                           │
│                     ┌───────────────────────┼───────────────────────┐   │
│                     │                       │                       │   │
│                     ▼                       ▼                       ▼   │
│           ┌─────────────────┐   ┌─────────────────┐   ┌─────────────┐   │
│           │  Intent         │   │  PostgreSQL     │   │  FAISS      │   │
│           │  Classifier     │   │  Database       │   │  Vector DB  │   │
│           │  (Azure GPT-4o) │   │  (User Data)    │   │  (Policies) │   │
│           └────────┬────────┘   └─────────────────┘   └─────────────┘   │
│                    │                                                     │
│        ┌───────────┼───────────┬───────────────────┐                    │
│        ▼           ▼           ▼                   ▼                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐   ┌──────────────┐              │
│  │ Greeting │ │ Personal │ │  Leave   │   │    RAG       │              │
│  │ Handler  │ │  Data    │ │  Action  │   │   Agent      │              │
│  │          │ │  Agent   │ │  Agent   │   │ (LangGraph)  │              │
│  └──────────┘ └──────────┘ └──────────┘   └──────────────┘              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. High-Level Architecture

```mermaid
graph TB
    subgraph "Client Layer"
        UI[React Frontend<br/>Port 3000]
    end
    
    subgraph "API Layer"
        API[FastAPI Backend<br/>Port 8000]
        AUTH[Auth Router<br/>/api/auth/*]
        QUERY[Query Router<br/>/api/query]
        SYS[System Router<br/>/health, /version]
    end
    
    subgraph "Agent Layer"
        IC[Intent Classifier<br/>Azure GPT-4o]
        GH[Greeting Handler<br/>Pattern Matching]
        PDA[Personal Data Agent<br/>Database Queries]
        LAA[Leave Action Agent<br/>Multi-Step Flow]
        RAG[RAG Agent<br/>LangGraph Workflow]
    end
    
    subgraph "Service Layer"
        RS[RAG Service]
        SS[Session Service<br/>In-Memory Storage]
    end
    
    subgraph "Data Layer"
        PG[(PostgreSQL<br/>hr_rag_db)]
        FAISS[(FAISS<br/>Vector Store)]
        DOCS[HR Policy<br/>Documents]
    end
    
    subgraph "External Services"
        AZURE[Azure OpenAI<br/>GPT-4o + Embeddings]
    end
    
    UI -->|HTTP/REST| API
    API --> AUTH
    API --> QUERY
    API --> SYS
    
    QUERY --> IC
    IC --> GH
    IC --> PDA
    IC --> LAA
    IC --> RAG
    
    RAG --> RS
    QUERY --> SS
    
    PDA --> PG
    LAA --> PG
    RS --> FAISS
    FAISS --> DOCS
    
    IC --> AZURE
    LAA --> AZURE
    RAG --> AZURE
```

---

## 3. Frontend Architecture

### Component Hierarchy

```mermaid
graph TB
    subgraph "React Application"
        APP[App.js]
        AC[AuthContext]
        
        subgraph "Components"
            LOGIN[Login.jsx]
            CC[ChatContainer.jsx]
            ML[MessageList.jsx]
            MB[MessageBubble.jsx]
            IB[InputBox.jsx]
            CP[CitationPanel.jsx]
        end
    end
    
    APP --> AC
    AC --> LOGIN
    AC --> CC
    CC --> ML
    CC --> IB
    CC --> CP
    ML --> MB
```

### Frontend File Structure

```
frontend/
├── public/
│   └── index.html
├── src/
│   ├── App.js                 # Main app with auth routing
│   ├── App.css                # Global styles
│   ├── index.js               # React entry point
│   ├── context/
│   │   └── AuthContext.jsx    # Authentication state management
│   └── components/
│       ├── Login.jsx          # Login form
│       ├── Login.css
│       ├── ChatContainer.jsx  # Main chat interface
│       ├── ChatContainer.css
│       ├── MessageList.jsx    # Message history display
│       ├── MessageList.css
│       ├── MessageBubble.jsx  # Individual message
│       ├── MessageBubble.css
│       ├── InputBox.jsx       # User input field
│       ├── InputBox.css
│       ├── CitationPanel.jsx  # Policy citations display
│       └── CitationPanel.css
└── package.json
```

### Component Responsibilities

| Component | Responsibility |
|-----------|----------------|
| `App.js` | Root component, auth routing |
| `AuthContext` | JWT token storage, login/logout state |
| `Login` | Credential input, auth API calls |
| `ChatContainer` | Main layout, API communication |
| `MessageList` | Scrollable message history |
| `MessageBubble` | User/assistant message styling |
| `InputBox` | Text input, send button |
| `CitationPanel` | Display policy sources |

---

## 4. Backend Architecture

### FastAPI Application Structure

```mermaid
graph TB
    subgraph "FastAPI Application (main.py)"
        MAIN[FastAPI App]
        CORS[CORS Middleware]
        LIFE[Lifespan Events]
        EXC[Exception Handler]
    end
    
    subgraph "Routers"
        AR[auth.py<br/>/api/auth/login]
        QR[query.py<br/>/api/query]
        SR[system.py<br/>/health, /version]
    end
    
    subgraph "Dependencies"
        JWT[JWT Handler]
        DB[Database Session]
        USER[Current User]
    end
    
    MAIN --> CORS
    MAIN --> LIFE
    MAIN --> EXC
    MAIN --> AR
    MAIN --> QR
    MAIN --> SR
    
    AR --> JWT
    AR --> DB
    QR --> USER
    QR --> DB
```

### Backend File Structure

```
backend/
├── main.py                    # FastAPI app entry point
├── config.py                  # Environment configuration
├── models.py                  # Pydantic request/response models
├── requirements.txt           # Python dependencies
│
├── routers/
│   ├── __init__.py
│   ├── auth.py               # POST /api/auth/login
│   ├── query.py              # POST /api/query (main endpoint)
│   └── system.py             # GET /health, /version
│
├── auth/
│   ├── __init__.py
│   ├── jwt_handler.py        # Token creation/validation
│   ├── password.py           # Password hashing (SHA256)
│   └── dependencies.py       # FastAPI dependencies
│
├── agents/
│   ├── __init__.py
│   ├── intent_classifier.py  # LLM-based intent detection
│   ├── personal_data_agent.py # Database queries (no LLM)
│   ├── leave_action_agent.py # Multi-step leave flow
│   └── tool_enabled_agent.py # Base agent with tools
│
├── services/
│   ├── __init__.py
│   ├── rag_service.py        # LangGraph RAG wrapper
│   └── session_service.py    # Conversation history
│
├── tools/
│   ├── __init__.py
│   ├── action_tools.py       # Leave application tools
│   ├── leave_tools.py        # Leave balance tools
│   └── policy_tools.py       # Policy search tools
│
├── database/
│   ├── __init__.py
│   ├── connection.py         # SQLAlchemy setup
│   ├── models.py             # ORM models
│   ├── seed_data.py          # Initial data
│   └── seed_test_data.py     # Test data
│
└── session_models_pkg/
    ├── __init__.py
    └── session_models.py     # Session data classes
```

---

## 5. Multi-Agent System

### Agent Routing Flow

```mermaid
flowchart TB
    START([User Query]) --> SS[Session Service<br/>Get Context]
    SS --> IC{Intent Classifier<br/>Azure GPT-4o}
    
    IC -->|greeting| GH[Greeting Handler<br/>Pattern Matching]
    IC -->|personal_data| PDA[Personal Data Agent<br/>Database Only]
    IC -->|leave_action| LAA[Leave Action Agent<br/>Multi-Step + LLM]
    IC -->|policy_question| RAG[RAG Agent<br/>LangGraph Workflow]
    
    GH --> RESP[Format Response]
    PDA --> RESP
    LAA --> RESP
    RAG --> RESP
    
    RESP --> STORE[Store in Session]
    STORE --> RETURN([Return to User])
    
    style IC fill:#f9f,stroke:#333,stroke-width:2px
    style RAG fill:#bbf,stroke:#333,stroke-width:2px
    style LAA fill:#bfb,stroke:#333,stroke-width:2px
```

### Intent Classification

```mermaid
graph LR
    subgraph "Intent Types"
        G[greeting<br/>hi, hello, thanks, bye]
        P[personal_data<br/>my balance, my history]
        L[leave_action<br/>apply leave, request days off]
        Q[policy_question<br/>what is the policy...]
    end
    
    INPUT[User Message] --> CLASSIFY{LLM Classifier}
    CLASSIFY --> G
    CLASSIFY --> P
    CLASSIFY --> L
    CLASSIFY --> Q
```

### Agent Comparison

| Agent | LLM Tokens | Database | Multi-Step | Use Case |
|-------|-----------|----------|------------|----------|
| Greeting Handler | 0 | No | No | Casual chat |
| Personal Data Agent | 0 | Yes | No | Balance/history queries |
| Leave Action Agent | ~200/request | Yes | Yes | Leave applications |
| RAG Agent | ~500-1000 | FAISS | No | Policy questions |

---

## 6. RAG Pipeline (LangGraph)

### LangGraph Workflow

```mermaid
flowchart TB
    subgraph "LangGraph RAG Workflow"
        START([Input Question]) --> VI[validate_input]
        VI --> RD[retrieve_docs<br/>FAISS Search]
        RD --> CQ{check_quality<br/>L2 Distance Score}
        
        CQ -->|score < 1.0<br/>HIGH QUALITY| GA[generate_answer<br/>GPT-4o]
        CQ -->|1.0-1.5<br/>MEDIUM QUALITY| RR[retry_retrieval<br/>Query Expansion]
        CQ -->|score > 1.5<br/>LOW QUALITY| REF[refuse<br/>Cannot Answer]
        
        RR --> RD
        
        GA --> VG{validate_grounding}
        VG -->|PASS| FIN[finalize]
        VG -->|FAIL<br/>retry < 2| RG[retry_generation]
        RG --> VG
        
        FIN --> FO[format_output]
        FO --> END([Return Answer])
        REF --> END
    end
    
    style CQ fill:#ff9,stroke:#333,stroke-width:2px
    style VG fill:#ff9,stroke:#333,stroke-width:2px
```

### RAG State Object

```python
class RAGState(TypedDict):
    # Input
    question: str
    
    # Retrieval
    retrieved_docs: List[Document]
    retrieval_score: float
    
    # Generation
    draft_answer: str
    final_answer: str
    citations: List[Dict]
    
    # Quality metrics
    confidence: float
    validation_score: float
    validation_passed: bool
    
    # Workflow tracking
    retry_count: int
    generation_retry_count: int
    workflow_path: List[str]
    route_decision: str
```

### Quality Control Thresholds

| L2 Distance | Quality | Action |
|-------------|---------|--------|
| < 1.0 | High | Generate answer directly |
| 1.0 - 1.5 | Medium | Retry with query expansion (max 2) |
| > 1.5 | Low | Refuse to answer |

---

## 7. Database Architecture

### Entity Relationship Diagram

```mermaid
erDiagram
    USERS {
        int id PK
        string employee_id UK
        string email UK
        string password_hash
        string full_name
        string department
        datetime created_at
    }
    
    LEAVE_BALANCES {
        int id PK
        int user_id FK
        int year
        string leave_type
        decimal total_days
        decimal used_days
        decimal pending_days
    }
    
    LEAVE_APPLICATIONS {
        int id PK
        string application_number UK
        int user_id FK
        string leave_type
        date start_date
        date end_date
        decimal total_days
        text reason
        string status
        datetime applied_at
        datetime approved_at
        text comments
    }
    
    USERS ||--o{ LEAVE_BALANCES : "has"
    USERS ||--o{ LEAVE_APPLICATIONS : "submits"
```

### Database Tables

#### Users Table
```sql
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    employee_id VARCHAR(20) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(255) NOT NULL,
    department VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### Leave Balances Table
```sql
CREATE TABLE leave_balances (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    year INTEGER NOT NULL,
    leave_type VARCHAR(50) NOT NULL,  -- 'annual', 'sick', 'personal'
    total_days DECIMAL(5,1) NOT NULL,
    used_days DECIMAL(5,1) DEFAULT 0,
    pending_days DECIMAL(5,1) DEFAULT 0,
    UNIQUE(user_id, year, leave_type)
);
```

#### Leave Applications Table
```sql
CREATE TABLE leave_applications (
    id SERIAL PRIMARY KEY,
    application_number VARCHAR(20) UNIQUE NOT NULL,
    user_id INTEGER REFERENCES users(id),
    leave_type VARCHAR(50) NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    total_days DECIMAL(5,1) NOT NULL,
    reason TEXT,
    status VARCHAR(20) DEFAULT 'pending',
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    approved_at TIMESTAMP,
    comments TEXT
);
```

### Test Users

| Email | Password | Department |
|-------|----------|------------|
| john@company.com | password123 | Engineering |
| sarah@company.com | password123 | HR |
| mike@company.com | password123 | Marketing |
| jane@company.com | password123 | Finance |
| bob@company.com | password123 | Engineering |
| lisa@company.com | password123 | Operations |

---

## 8. Authentication Flow

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as Auth Router
    participant J as JWT Handler
    participant D as Database
    
    U->>F: Enter credentials
    F->>A: POST /api/auth/login
    A->>D: Query user by email
    D-->>A: User record
    A->>A: Verify password (SHA256)
    A->>J: Create JWT token
    J-->>A: Access token
    A-->>F: {token, user_info}
    F->>F: Store token in localStorage
    F-->>U: Redirect to chat
    
    Note over F,A: Subsequent requests
    F->>A: POST /api/query<br/>Authorization: Bearer <token>
    A->>J: Validate token
    J-->>A: User data
    A-->>F: Response
```

### JWT Token Structure

```json
{
  "sub": "john@company.com",
  "exp": 1738234567,
  "iat": 1738148167
}
```

---

## 9. Leave Application Workflow

### Multi-Step Conversation Flow

```mermaid
stateDiagram-v2
    [*] --> ParseRequest: User: "I need 2 days leave Feb 20-21"
    
    ParseRequest --> CheckLeaveType: Parse with GPT-4o
    
    CheckLeaveType --> AskLeaveType: Leave type not specified
    CheckLeaveType --> ValidateEligibility: Leave type specified
    
    AskLeaveType --> ShowBalances: Display available balances
    ShowBalances --> WaitForType: User selects type
    WaitForType --> ValidateEligibility: "annual"/"sick"/"personal"
    
    ValidateEligibility --> AskConfirmation: Valid request
    ValidateEligibility --> Rejected: Invalid (overlap, balance, etc.)
    
    AskConfirmation --> WaitForConfirm: Show summary
    WaitForConfirm --> Submit: User: "yes"
    WaitForConfirm --> Cancelled: User: "no"
    
    Submit --> Success: Auto-approved
    
    Success --> [*]
    Cancelled --> [*]
    Rejected --> [*]
```

### Leave Validation Rules

| Rule | Check | Error Message |
|------|-------|---------------|
| Balance | `remaining_days >= requested_days` | Insufficient balance |
| Overlap | No approved leaves in date range | Dates overlap with existing |
| Max Days | `working_days <= 10` (annual) | Cannot exceed 10 consecutive days |
| Notice | `days_until_start >= 2` (annual) | Requires 2 days advance notice |

### Action Tools

```mermaid
graph LR
    subgraph "Action Tools"
        PARSE[parse_leave_request<br/>GPT-4o JSON Mode]
        CHECK[check_eligibility<br/>Database Validation]
        SUBMIT[submit_leave_application<br/>Transaction + Commit]
        CALC[calculate_working_days<br/>Exclude Weekends]
    end
    
    USER[User Request] --> PARSE
    PARSE --> CHECK
    CHECK --> SUBMIT
    CALC -.-> CHECK
    CALC -.-> SUBMIT
```

---

## 10. Session Management

### Session Architecture

```mermaid
graph TB
    subgraph "Session Service (In-Memory)"
        STORE[(sessions: Dict<br/>user_id → ConversationSession)]
        
        subgraph "ConversationSession"
            META[user_id, session_id<br/>created_at, last_active]
            MSGS[messages: List<Message>]
        end
        
        subgraph "Message"
            ROLE[role: USER/ASSISTANT]
            CONTENT[content: str]
            INTENT[intent: str]
            AGENTS[agents_used: List]
        end
    end
    
    STORE --> META
    META --> MSGS
    MSGS --> ROLE
    MSGS --> CONTENT
    MSGS --> INTENT
    MSGS --> AGENTS
```

### Session Features

| Feature | Implementation |
|---------|----------------|
| Storage | In-memory Python dict |
| Timeout | 30 minutes inactivity |
| Context | Last 3 messages for LLM |
| Multi-user | Isolated by user_id |
| Cleanup | Automatic expired session removal |

### Context-Aware Classification

```python
# Without context (~50 tokens)
classify_intent("What about sick leave?")  
# → "policy_question" (generic)

# With context (~80-120 tokens)
context = "User asked about annual leave balance"
classify_intent_with_context("What about sick leave?", context)  
# → "personal_data" (understood as follow-up)
```

---

## 11. Data Flow Diagrams

### Complete Query Flow

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant R as Query Router
    participant S as Session Service
    participant I as Intent Classifier
    participant A as Agent (varies)
    participant D as Database
    participant V as Vector Store
    participant L as Azure LLM
    
    U->>F: Enter question
    F->>R: POST /api/query
    
    R->>S: Get conversation context
    S-->>R: Last 3 messages
    
    R->>I: Classify intent + context
    I->>L: LLM classification
    L-->>I: Intent result
    I-->>R: {intent, is_followup}
    
    R->>S: Store user message
    
    alt intent = greeting
        R->>R: Pattern matching response
    else intent = personal_data
        R->>A: Personal Data Agent
        A->>D: Query balances/history
        D-->>A: User data
        A-->>R: Formatted response
    else intent = leave_action
        R->>A: Leave Action Agent
        A->>L: Parse request
        A->>D: Validate eligibility
        A-->>R: Confirmation prompt
    else intent = policy_question
        R->>A: RAG Agent
        A->>V: Retrieve documents
        V-->>A: Relevant chunks
        A->>L: Generate answer
        L-->>A: Answer + citations
        A-->>R: Response
    end
    
    R->>S: Store assistant message
    R-->>F: QueryResponse
    F-->>U: Display answer
```

### Vector Store Data Flow

```mermaid
flowchart LR
    subgraph "Data Ingestion (Offline)"
        MD[HR Policy<br/>Markdown Files] --> CHUNK[Document<br/>Chunker]
        CHUNK --> EMB[Azure<br/>Embeddings]
        EMB --> FAISS[(FAISS<br/>Index)]
    end
    
    subgraph "Query Time"
        Q[User Question] --> QEMB[Query<br/>Embedding]
        QEMB --> SEARCH[Similarity<br/>Search]
        FAISS --> SEARCH
        SEARCH --> DOCS[Top-K<br/>Documents]
        DOCS --> LLM[GPT-4o<br/>Generation]
        LLM --> ANS[Answer +<br/>Citations]
    end
```

---

## 12. Technology Stack

### Full Stack Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        TECHNOLOGY STACK                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    FRONTEND                              │   │
│  │  React 18 • JavaScript • CSS • Axios                    │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                         HTTP/REST                               │
│                              │                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    BACKEND                               │   │
│  │  Python 3.11 • FastAPI • Pydantic • Uvicorn             │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│         ┌────────────────────┼────────────────────┐            │
│         │                    │                    │            │
│  ┌──────┴──────┐     ┌──────┴──────┐     ┌──────┴──────┐      │
│  │   AI/ML     │     │  DATABASE   │     │   VECTOR    │      │
│  │             │     │             │     │             │      │
│  │ Azure GPT-4o│     │ PostgreSQL  │     │   FAISS     │      │
│  │ LangGraph   │     │ SQLAlchemy  │     │ Embeddings  │      │
│  │ LangChain   │     │             │     │             │      │
│  └─────────────┘     └─────────────┘     └─────────────┘      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Dependencies

#### Backend (Python)
```
fastapi==0.109.0
uvicorn==0.27.0
pydantic==2.5.3
sqlalchemy==2.0.25
psycopg2-binary==2.9.9
python-jose==3.3.0
python-dotenv==1.0.0
openai==1.12.0
langchain==0.1.0
langchain-openai==0.0.5
langgraph==0.0.20
faiss-cpu==1.7.4
```

#### Frontend (JavaScript)
```json
{
  "react": "^18.2.0",
  "react-dom": "^18.2.0",
  "axios": "^1.6.0",
  "react-markdown": "^9.0.0"
}
```

---

## 13. Directory Structure

### Complete Project Structure

```
hr-rag-langgraph-project/
│
├── 📁 backend/                      # FastAPI Backend
│   ├── 📄 main.py                   # Application entry point
│   ├── 📄 config.py                 # Environment configuration
│   ├── 📄 models.py                 # Pydantic models
│   │
│   ├── 📁 routers/                  # API Routes
│   │   ├── auth.py                  # /api/auth/login
│   │   ├── query.py                 # /api/query (main)
│   │   └── system.py                # /health, /version
│   │
│   ├── 📁 agents/                   # AI Agents
│   │   ├── intent_classifier.py     # Query routing
│   │   ├── personal_data_agent.py   # Balance/history
│   │   ├── leave_action_agent.py    # Leave applications
│   │   └── tool_enabled_agent.py    # Base agent
│   │
│   ├── 📁 services/                 # Business Logic
│   │   ├── rag_service.py           # LangGraph wrapper
│   │   └── session_service.py       # Conversation state
│   │
│   ├── 📁 tools/                    # Agent Tools
│   │   ├── action_tools.py          # Leave submission
│   │   ├── leave_tools.py           # Balance queries
│   │   └── policy_tools.py          # Policy search
│   │
│   ├── 📁 database/                 # Database Layer
│   │   ├── connection.py            # SQLAlchemy setup
│   │   ├── models.py                # ORM models
│   │   └── seed_data.py             # Initial data
│   │
│   ├── 📁 auth/                     # Authentication
│   │   ├── jwt_handler.py           # Token management
│   │   ├── password.py              # Password hashing
│   │   └── dependencies.py          # FastAPI deps
│   │
│   └── 📁 session_models_pkg/       # Session Models
│       └── session_models.py        # Data classes
│
├── 📁 frontend/                     # React Frontend
│   ├── 📁 public/
│   │   └── index.html
│   ├── 📁 src/
│   │   ├── App.js                   # Main component
│   │   ├── 📁 context/
│   │   │   └── AuthContext.jsx      # Auth state
│   │   └── 📁 components/
│   │       ├── Login.jsx            # Login form
│   │       ├── ChatContainer.jsx    # Chat UI
│   │       ├── MessageList.jsx      # Messages
│   │       ├── MessageBubble.jsx    # Message item
│   │       ├── InputBox.jsx         # Input field
│   │       └── CitationPanel.jsx    # Citations
│   └── package.json
│
├── 📁 src/                          # RAG Core (LangGraph)
│   ├── langgraph_rag.py             # Main workflow
│   ├── faiss_vector_store.py        # Vector store
│   ├── document_loader.py           # Load policies
│   ├── document_chunker.py          # Text splitting
│   ├── embedding_generator.py       # Azure embeddings
│   ├── similarity_search.py         # FAISS search
│   └── answer_evaluator.py          # Quality scoring
│
├── 📁 data/                         # Data Files
│   ├── 📁 hr_policies/              # Policy documents
│   │   ├── leave_policy.md
│   │   ├── attendance_policy.md
│   │   ├── wfh_policy.md
│   │   ├── probation_policy.md
│   │   └── opd_claims_policy.md
│   └── 📁 evaluation/               # Test datasets
│
├── 📁 faiss_db/                     # Vector Database
│   ├── hr_policies.index            # FAISS index
│   └── hr_policies.metadata         # Document metadata
│
├── 📄 .env                          # Environment variables
├── 📄 README.md                     # Project readme
├── 📄 ARCHITECTURE.md               # This file
└── 📄 requirements.txt              # Python dependencies
```

---

## 🎯 Key Architectural Patterns

### 1. **Multi-Agent Router Pattern**
- Single entry point routes to specialized agents
- Each agent has specific capabilities and token costs
- Enables efficient resource utilization

### 2. **Tool-Enabled Agents**
- Agents can call tools (functions) to perform actions
- Azure OpenAI function calling for structured outputs
- Database tools return data without LLM tokens

### 3. **Stateful Conversations**
- Session service maintains conversation history
- Context passed to LLM for follow-up understanding
- Timeout-based session cleanup

### 4. **RAG with Quality Control**
- LangGraph enables conditional routing
- Retry loops for medium-quality retrievals
- Validation ensures grounded answers

### 5. **Separation of Concerns**
- Frontend: Presentation only
- Backend: Business logic + API
- Agents: AI reasoning
- Tools: Database operations
- Services: Shared functionality

---

## 📊 Performance Characteristics

| Component | Latency | Token Cost |
|-----------|---------|------------|
| Greeting Handler | ~5ms | 0 |
| Personal Data Agent | ~50ms | 0 |
| Intent Classifier | ~500ms | ~50-120 |
| Leave Action (parse) | ~800ms | ~200 |
| RAG Query | ~2-5s | ~500-1000 |

---

## 🔮 Future Enhancements (Phase 4-5)

1. **Redis Session Storage** - Persistent, scalable sessions
2. **Observability** - Logging, metrics, tracing
3. **Policy Expert Agent** - Enhanced RAG with tools
4. **Multi-language Support** - Internationalization
5. **Approval Workflow** - Manager approval integration

---

*Documentation generated: January 2026*  
*Project: HR RAG Multi-Agent System - Learning Agentic AI*
