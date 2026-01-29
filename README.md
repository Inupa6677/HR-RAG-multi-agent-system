# 🤖 HR RAG Multi-Agent System

> A multi-agent RAG (Retrieval-Augmented Generation) system for HR policy Q&A and leave management. Built with LangGraph, FastAPI, React, Azure OpenAI, and FAISS.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![React](https://img.shields.io/badge/React-18-blue.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.0.20-purple.svg)

## ✨ Features

- **🎯 Intent-Based Routing** - Automatically routes queries to specialized agents
- **🔧 Tool-Enabled Agents** - Agents use tools for database queries and LLM calls
- **💬 Multi-Step Conversations** - Stateful leave application workflow
- **📚 RAG with Quality Control** - LangGraph workflow with validation loops
- **🔐 JWT Authentication** - Secure user authentication
- **📊 Session Management** - Conversation history tracking

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    HR RAG MULTI-AGENT SYSTEM                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐         ┌─────────────────────────────────┐   │
│  │   React     │  HTTP   │         FastAPI Backend          │   │
│  │  Frontend   │◄───────►│    (Multi-Agent Router)          │   │
│  └─────────────┘         └──────────────┬──────────────────┘   │
│                                         │                       │
│              ┌──────────────────────────┼──────────────────┐   │
│              │                          │                  │   │
│              ▼                          ▼                  ▼   │
│    ┌─────────────────┐     ┌─────────────────┐    ┌────────┐  │
│    │ Intent Classifier│     │   PostgreSQL    │    │ FAISS  │  │
│    │  (Azure GPT-4o)  │     │    Database     │    │ Vector │  │
│    └────────┬────────┘     └─────────────────┘    │   DB   │  │
│             │                                      └────────┘  │
│    ┌────────┼────────┬──────────────┐                         │
│    ▼        ▼        ▼              ▼                         │
│ ┌──────┐ ┌──────┐ ┌──────┐  ┌──────────────┐                  │
│ │Greet │ │Person│ │Leave │  │  RAG Agent   │                  │
│ │Handle│ │ Data │ │Action│  │ (LangGraph)  │                  │
│ └──────┘ └──────┘ └──────┘  └──────────────┘                  │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- PostgreSQL 14+
- Azure OpenAI API access

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/hr-rag-multi-agent-system.git
cd hr-rag-multi-agent-system
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env with your actual values
```

### 3. Set up Backend

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Set up database
# Create PostgreSQL database named 'hr_rag_db'
# Run seed scripts to populate initial data

# Start backend server
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Set up Frontend

```bash
cd frontend
npm install
npm start
```

### 5. Access the application

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## 👤 Test Users

| Email | Password | Department |
|-------|----------|------------|
| john@company.com | password123 | Engineering |
| sarah@company.com | password123 | HR |
| mike@company.com | password123 | Marketing |

## 📁 Project Structure

```
hr-rag-multi-agent-system/
├── backend/                    # FastAPI Backend
│   ├── agents/                 # AI Agents
│   │   ├── intent_classifier.py
│   │   ├── personal_data_agent.py
│   │   └── leave_action_agent.py
│   ├── routers/               # API Routes
│   ├── services/              # Business Logic
│   ├── tools/                 # Agent Tools
│   └── database/              # ORM Models
├── frontend/                   # React Frontend
│   └── src/components/        # UI Components
├── src/                       # RAG Core (LangGraph)
│   ├── langgraph_rag.py       # Main workflow
│   └── faiss_vector_store.py  # Vector store
├── data/hr_policies/          # Policy documents
└── faiss_db/                  # Vector database
```

## 🤖 Agent Types

| Agent | Purpose | LLM Tokens |
|-------|---------|------------|
| **Greeting Handler** | Casual conversation | 0 |
| **Personal Data Agent** | Leave balance/history | 0 |
| **Leave Action Agent** | Leave applications | ~200 |
| **RAG Agent** | Policy questions | ~500-1000 |

## 💡 Example Interactions

```
User: "Hi"
Bot: "Hi John! 👋 How can I help you today?"

User: "What's my leave balance?"
Bot: "Here's your leave balance for 2026:
      Annual: 12 days remaining
      Sick: 10 days remaining
      Personal: 5 days remaining"

User: "I need 2 days off on February 20-21"
Bot: "I see you want to apply for leave from 2026-02-20 to 2026-02-21.
      What type of leave? Here are your balances:
      • Annual: 12 days available
      • Sick: 10 days available"

User: "What is the WFH policy?"
Bot: "[RAG-generated answer with citations from policy documents]"
```

## 🛠️ Technology Stack

- **Backend**: Python, FastAPI, SQLAlchemy, Pydantic
- **Frontend**: React, JavaScript, Axios
- **AI/ML**: Azure OpenAI (GPT-4o), LangGraph, LangChain
- **Database**: PostgreSQL, FAISS
- **Auth**: JWT (python-jose)

## 📚 Documentation

- [Architecture Details](ARCHITECTURE.md) - Complete system architecture
- [Backend Architecture](BACKEND_ARCHITECTURE.md) - Backend-specific docs
- [API Documentation](http://localhost:8000/docs) - Swagger UI (when running)

## 🎓 Learning Outcomes

This project demonstrates:

1. **Multi-Agent Patterns** - Router pattern for specialized agents
2. **Tool-Enabled Agents** - Azure OpenAI function calling
3. **RAG with LangGraph** - Stateful workflows with quality control
4. **Agentic Conversations** - Multi-step stateful interactions
5. **Production Patterns** - Auth, session management, error handling

## 📝 License

MIT License - feel free to use for learning and projects.

---

*Built as a learning project for Agentic AI patterns - January 2026*
