# AyurGenix Backend

AyurGenix Backend is a FastAPI service for an Ayurvedic AI assistant powered by an agentic retrieval augmented generation pipeline. It combines JWT authentication, PostgreSQL persistence, Pinecone vector search, Groq-hosted LLM generation, conversation memory, usage tracking, confidence gating, and streaming responses.

The backend is designed for a production-style API deployment while remaining simple enough to run locally or in Docker.

> Medical disclaimer: AyurGenix provides educational Ayurvedic information only. It is not a substitute for professional medical diagnosis, treatment, or emergency care.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Request Flow](#request-flow)
- [RAG Pipeline](#rag-pipeline)
- [Database Model](#database-model)
- [Environment Variables](#environment-variables)
- [Local Setup](#local-setup)
- [Docker Setup](#docker-setup)
- [API Reference](#api-reference)
- [Authentication](#authentication)
- [Usage Limits](#usage-limits)
- [Development Notes](#development-notes)
- [Production Checklist](#production-checklist)
- [Troubleshooting](#troubleshooting)

## Features

- FastAPI application with interactive OpenAPI documentation.
- JWT bearer authentication for signup, login, and protected user routes.
- Argon2 password hashing through Passlib.
- PostgreSQL persistence using SQLAlchemy ORM.
- Conversation and message history per authenticated user.
- Agentic Ayurvedic RAG pipeline with:
  - query intent classification,
  - Ayurvedic entity extraction,
  - multi-query expansion,
  - Pinecone retrieval,
  - multi-factor reranking,
  - Groq LLM answer generation,
  - source citation support,
  - response confidence scoring.
- Low-confidence answer guardrail.
- Per-user usage tracking for daily and lifetime query/token counts.
- Streaming chat endpoint.
- Request logging middleware with request IDs and processing time headers.
- Global exception handler for internal server errors.
- Dockerfile and Docker Compose support.
- Optional LangSmith tracing.

## Architecture

```text
Client
  |
  | HTTP / JSON / Bearer JWT
  v
FastAPI app (main.py)
  |
  |-- auth/      Signup, login, JWT validation
  |-- chat/      Conversation APIs and RAG chat orchestration
  |-- usage/     Quota checks and usage reporting
  |-- admin/     Platform-level stats
  |-- core/      Middleware, config, exception handling
  |-- db/        SQLAlchemy models, CRUD, sessions
  |
  v
RobustAyurvedicRAG (agentic_rag_core.py)
  |
  |-- SentenceTransformer embeddings
  |-- Pinecone vector index
  |-- Groq chat completions
  |-- Conversation memory
  v
Ayurvedic answer with sources and confidence score
```

## Technology Stack

| Area | Technology |
| --- | --- |
| API framework | FastAPI |
| ASGI server | Uvicorn / Gunicorn with Uvicorn worker |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Auth | JWT with `python-jose`, HTTP bearer tokens |
| Password hashing | Passlib with Argon2 |
| Vector database | Pinecone |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM provider | Groq |
| LLM model | `llama-3.3-70b-versatile` |
| Optional tracing | LangSmith |
| Containerization | Docker, Docker Compose |

## Project Structure

```text
.
|-- main.py                  # FastAPI app, middleware, routers, startup RAG initialization
|-- agentic_rag_core.py      # Agentic RAG engine: memory, retrieval, reranking, generation
|-- requirements.txt         # Python dependencies
|-- requirements.lock.txt    # Locked dependency snapshot
|-- Dockerfile               # Production-style container image
|-- docker-compose.yml       # Local Docker Compose service
|-- .env.example             # Example environment variables
|-- admin/
|   `-- routes.py            # Platform statistics endpoint
|-- auth/
|   |-- routes.py            # Signup and login endpoints
|   |-- schemas.py           # Auth request/response models
|   `-- security.py          # JWT, password hashing, current-user dependency
|-- chat/
|   |-- routes.py            # Chat and conversation endpoints
|   |-- schemas.py           # Chat, conversation, and message schemas
|   |-- service.py           # Chat orchestration and persistence
|   `-- stream.py            # Streaming chat endpoint
|-- core/
|   |-- config.py            # Simple application settings
|   |-- exceptions.py        # Global exception handler
|   |-- limits.py            # Limit constants
|   |-- middleware.py        # Request logging middleware
|   `-- secuirity.py         # Legacy bcrypt helper module
|-- db/
|   |-- base.py              # SQLAlchemy declarative base
|   |-- crud.py              # Database CRUD helpers
|   |-- init_db.py           # Table creation script
|   |-- models.py            # User, Conversation, Message, Usage models
|   |-- session.py           # Database engine and session dependency
|   `-- test_db.py           # Simple database connectivity helper
`-- usage/
    |-- deps.py              # FastAPI quota dependency
    |-- routes.py            # User usage endpoint
    |-- schemas.py           # Usage schema
    `-- service.py           # Limit enforcement logic
```

## Request Flow

1. A user signs up or logs in through `/auth/signup` or `/auth/login`.
2. The API returns a JWT access token.
3. The client sends the token in the `Authorization: Bearer <token>` header.
4. Protected routes resolve the current user through `auth.security.get_current_user`.
5. Chat requests pass through daily usage checks.
6. The chat service creates or validates a conversation.
7. The user message is persisted.
8. Recent conversation history is loaded from PostgreSQL.
9. The RAG engine reconstructs session memory and generates an answer.
10. The assistant response is stored.
11. Usage counters are incremented.
12. The API returns the answer, confidence score, sources, and conversation ID.

## RAG Pipeline

The core RAG implementation lives in `agentic_rag_core.py`.

### 1. Conversational Memory

`ConversationalMemory` keeps recent session messages and extracts lightweight user profile signals such as doshas and health concerns mentioned by the user.

### 2. Query Processing

`QueryProcessor` classifies the user query into intents such as:

- treatment
- prevention
- diet
- lifestyle
- symptoms
- causes
- diagnosis
- comparison
- definition
- recommendation
- general

It also extracts common Ayurvedic terms such as `vata`, `pitta`, `kapha`, `agni`, `ama`, `ojas`, `triphala`, `ashwagandha`, `brahmi`, and others.

### 3. Query Expansion

The original query is expanded into up to four related search queries based on intent and extracted Ayurvedic entities. This improves retrieval coverage in Pinecone.

### 4. Retrieval

Each expanded query is embedded with `sentence-transformers/all-MiniLM-L6-v2`, then searched against the configured Pinecone index. Retrieved matches include:

- document ID,
- text chunk,
- source name,
- page number,
- similarity score.

### 5. Reranking

`AdvancedReranker` ranks retrieved chunks using multiple signals:

- semantic similarity,
- intent keyword match,
- source diversity,
- text quality and length.

The top reranked contexts are passed to the LLM.

### 6. Generation

Groq chat completions generate the final answer using `llama-3.3-70b-versatile`. The system prompt changes according to the detected intent, for example Ayurvedic physician, nutritionist, lifestyle consultant, diagnostician, or scholar.

### 7. Confidence Scoring

The answer receives a confidence score based on:

- retrieval quality,
- number of source contexts,
- answer length,
- citation count,
- whether extracted entities appear in the answer.

If confidence is below `0.45`, the API replaces the generated answer with a safer clarification response and removes sources.

## Database Model

The backend uses SQLAlchemy models in `db/models.py`.

### User

Stores account and permission information.

| Field | Description |
| --- | --- |
| `id` | UUID primary key |
| `email` | Unique indexed email |
| `hashed_password` | Argon2 password hash |
| `is_active` | Account status flag |
| `is_admin` | Admin flag |
| `created_at` | UTC creation timestamp |

### Conversation

Groups messages for a user.

| Field | Description |
| --- | --- |
| `id` | UUID primary key |
| `user_id` | Owner user ID |
| `title` | Conversation title, defaulting to `New Chat` |
| `created_at` | UTC creation timestamp |

### Message

Stores user and assistant messages.

| Field | Description |
| --- | --- |
| `id` | UUID primary key |
| `conversation_id` | Parent conversation ID |
| `role` | `user` or `assistant` |
| `content` | Message text |
| `confidence` | Assistant confidence score when available |
| `prompt_tokens` | Prompt token count |
| `completion_tokens` | Completion token count |
| `total_tokens` | Total token count |
| `model_name` | Model used for generation |
| `created_at` | UTC creation timestamp |

### Usage

Tracks user quotas and lifetime usage.

| Field | Description |
| --- | --- |
| `id` | UUID primary key |
| `user_id` | Unique user ID |
| `total_queries` | Lifetime query count |
| `total_tokens` | Lifetime token count |
| `daily_queries` | Current daily query count |
| `daily_tokens` | Current daily token count |
| `last_request` | Last request timestamp |

## Environment Variables

Create a `.env` file in the repository root. You can start from `.env.example`.

```env
DATABASE_URL=postgresql://username:password@localhost:5432/ayurgenix
JWT_SECRET_KEY=replace-with-a-long-random-secret

PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX=ayurveda-rag-v2

GROQ_API_KEY=your-groq-api-key

ENV=dev
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_PROJECT=ayurgenix-agentic-rag
ENABLE_RAG_EVAL=false
```

| Variable | Required | Description |
| --- | --- | --- |
| `DATABASE_URL` | Yes | PostgreSQL connection string used by SQLAlchemy. |
| `JWT_SECRET_KEY` | Yes | Secret key for signing JWT access tokens. |
| `PINECONE_API_KEY` | Required for RAG | Pinecone API key. |
| `PINECONE_INDEX` | No | Pinecone index name. Defaults to `ayurveda-rag-v2`. |
| `GROQ_API_KEY` | Required for RAG | Groq API key for LLM generation. |
| `ENV` | No | Use `prod` to enable production CORS behavior. |
| `LANGCHAIN_TRACING_V2` | No | Enables LangSmith tracing when set to `true`. |
| `LANGCHAIN_API_KEY` | No | LangSmith API key when tracing is enabled. |
| `LANGCHAIN_PROJECT` | No | LangSmith project name. |
| `ENABLE_RAG_EVAL` | No | Reserved flag for RAG evaluation features. |

## Local Setup

### Prerequisites

- Python 3.10+
- PostgreSQL database
- Pinecone account and index
- Groq API key

### 1. Clone the Repository

```bash
git clone <repository-url>
cd AyurGenix-backend
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

For CPU-only Torch installation, use the same approach as the Dockerfile if needed:

```bash
pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
```

Update `.env` with your PostgreSQL, JWT, Pinecone, and Groq values.

### 5. Initialize Database Tables

```bash
python -m db.init_db
```

This creates the SQLAlchemy tables defined in `db/models.py`.

### 6. Start the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:

- API root: `http://localhost:8000/`
- Health check: `http://localhost:8000/health`
- Swagger docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Docker Setup

### Build and Run with Docker Compose

```bash
docker compose up --build
```

The service will be exposed at:

```text
http://localhost:8000
```

The Compose file mounts a Hugging Face cache volume at `/root/.cache/huggingface` to avoid repeatedly downloading embedding model assets.

### Build Docker Image Manually

```bash
docker build -t ayurgenix-backend .
docker run --env-file .env -p 8000:10000 ayurgenix-backend
```

The Dockerfile uses Gunicorn with Uvicorn workers and binds to `${PORT:-10000}` inside the container.

## API Reference

### Core

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` | No | Service metadata and feature list. |
| `GET` | `/health` | No | Health status, RAG load status, Pinecone index, LangSmith status. |
| `GET` | `/stats` | No | Basic model and RAG status. |
| `GET` | `/me` | Yes | Current authenticated user profile. |

### Authentication

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/auth/signup` | No | Create a user and return an access token. |
| `POST` | `/auth/login` | No | Authenticate a user and return an access token. |

#### Signup Request

```json
{
  "email": "user@example.com",
  "password": "strong-password"
}
```

#### Signup/Login Response

```json
{
  "access_token": "jwt-token",
  "token_type": "bearer"
}
```

### Chat

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/chat/` | Yes | Send a RAG chat query. Creates a conversation if `conversation_id` is omitted. |
| `POST` | `/chat/stream` | Yes | Stream generated response text. |
| `GET` | `/chat/conversations` | Yes | List the current user's conversations. |
| `GET` | `/chat/conversation/{conversation_id}` | Yes | List messages in a conversation owned by the user. |

#### Chat Request

```json
{
  "query": "What Ayurvedic diet is recommended for pitta imbalance?",
  "conversation_id": null
}
```

For follow-up messages, pass the returned `conversation_id`:

```json
{
  "query": "What should I avoid in summer?",
  "conversation_id": "7d5d0e77-2c24-40db-a0b7-8a0f25a7a1a1"
}
```

#### Chat Response

```json
{
  "conversation_id": "7d5d0e77-2c24-40db-a0b7-8a0f25a7a1a1",
  "answer": "Generated Ayurvedic answer...",
  "confidence": 0.78,
  "sources": [
    {
      "source": "classical_text.pdf",
      "page": 12,
      "score": 0.84,
      "text_preview": "Relevant source preview..."
    }
  ]
}
```

### Usage

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/usage/me` | Yes | Returns lifetime and daily usage for the current user. |

#### Usage Response

```json
{
  "email": "user@example.com",
  "total_queries": 42,
  "total_tokens": 15800,
  "daily_queries": 5,
  "daily_tokens": 2100,
  "last_request": "2026-05-09T12:00:00"
}
```

### Admin

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/admin/stats` | No | Platform-wide user, conversation, message, query, and token statistics. |

> Note: `/admin/stats` is currently not protected by an admin dependency. Add authentication and an `is_admin` check before exposing this endpoint publicly.

## Authentication

Protected endpoints require a bearer token:

```http
Authorization: Bearer <access_token>
```

JWT tokens:

- are signed with `JWT_SECRET_KEY`,
- use the `HS256` algorithm,
- store the user ID in the `sub` claim,
- expire after 24 hours.

Passwords are hashed with Argon2 in `auth/security.py`.

## Usage Limits

Usage checks are implemented in `usage/service.py`.

Current enforced limits:

| Limit | Value |
| --- | --- |
| Daily queries | `30` |
| Daily tokens | `30000` |

If a user exceeds the limit, the API returns HTTP `429`.

Usage is reset by comparing `last_request.date()` with the current date. Lifetime usage remains unchanged.

## Example cURL Flow

### 1. Sign Up

```bash
curl -X POST http://localhost:8000/auth/signup \
  -H "Content-Type: application/json" \
  -d '{"email":"user@example.com","password":"strong-password"}'
```

### 2. Login

```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"user@example.com","password":"strong-password"}'
```

### 3. Ask a Question

```bash
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <access_token>" \
  -d '{"query":"Suggest Ayurvedic lifestyle practices for better sleep."}'
```

### 4. Check Usage

```bash
curl http://localhost:8000/usage/me \
  -H "Authorization: Bearer <access_token>"
```

## Development Notes

- `main.py` loads `.env` and initializes the RAG system during FastAPI startup.
- `auth/security.py` and `db/session.py` require `JWT_SECRET_KEY` and `DATABASE_URL` at import time.
- If `PINECONE_API_KEY` or `GROQ_API_KEY` is missing, the API can still start, but RAG will not initialize and chat requests will fail.
- The chat route currently appears twice in `chat/routes.py`; the later route definition overrides the earlier one, so the explicit `enforce_usage_limits` dependency on the first definition is not applied by that final route.
- `core/secuirity.py` appears to be a legacy bcrypt helper and is not used by the active auth routes.
- `requirements.lock.txt` is present as a locked dependency snapshot; use it if your deployment workflow requires pinned versions.

## Production Checklist

Before deploying publicly, review the following:

- Replace `allow_origins=["*"]` with explicit trusted frontend origins.
- Protect `/admin/stats` with authentication and an admin authorization check.
- Remove duplicate route definitions in `chat/routes.py` so usage limits are consistently enforced.
- Add database migrations with Alembic instead of relying only on `Base.metadata.create_all`.
- Use a strong randomly generated `JWT_SECRET_KEY`.
- Store secrets in a managed secret store or deployment platform secret manager.
- Add structured logging and monitoring.
- Add automated tests for auth, chat, usage limits, and conversation ownership.
- Validate and sanitize user inputs according to your product safety requirements.
- Add rate limiting at the API gateway or middleware layer.
- Review medical safety copy and escalation guidance with qualified professionals.

## Troubleshooting

### `JWT_SECRET_KEY is not set`

Create a `.env` file and set:

```env
JWT_SECRET_KEY=replace-with-a-long-random-secret
```

### `DATABASE_URL is not set in .env`

Set a PostgreSQL connection string:

```env
DATABASE_URL=postgresql://username:password@localhost:5432/ayurgenix
```

### RAG status is `initializing`

Check:

- `PINECONE_API_KEY` is set,
- `PINECONE_INDEX` exists,
- `GROQ_API_KEY` is set,
- the Pinecone index contains vectors with `text`, `source`, and `page` metadata,
- the server logs for startup errors.

### First request is slow

The embedding model is loaded at startup and may be downloaded the first time the app runs. Docker Compose persists the Hugging Face cache in the `hf_cache` volume.

### Chat returns low-confidence fallback

The backend replaces answers with a clarification message when confidence is below `0.45`. Improve source quality, Pinecone metadata, query coverage, or reranking behavior to increase confidence.

## License

Add your repository license here before publishing.
