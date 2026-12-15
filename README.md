# AI GP Receptionist

A voice-enabled AI receptionist demonstration for a fictional GP practice. It combines a browser-based text/voice interface, retrieval-augmented generation (RAG), structured appointment-request capture, and basic emergency-phrase escalation.

**Live demo:** https://ai-gp-receptionist.onrender.com  
**GitHub:** https://github.com/Parinita-Jain/ai-gp-receptionist

> **Demo and safety notice:** This is an educational demonstration for the fictional Demo Riverside GP Practice. It is not a medical device or production clinical service. It does not diagnose, recommend treatment, issue prescriptions, confirm appointment slots, or connect to a real practice. Use fictional test data only; do not submit real patient or sensitive personal information.

## 1. Problem statement

A GP practice receptionist is often the first point of contact for people seeking basic practice information or help requesting an appointment. This project demonstrates how a conversational application could support limited administrative interactions: answering practice-information questions from an approved knowledge base, collecting details for an appointment request, and responding to configured emergency phrases with an urgent-help message.

The objective is to demonstrate an end-to-end AI application, not to automate clinical decision-making or replace reception staff.

## 2. Objectives and intended users

**Objectives**
- Provide a browser-based text and voice conversation experience.
- Answer supported practice-information questions using retrieved knowledge-base content.
- Generate concise receptionist-style responses using an LLM.
- Collect appointment-request details through a multi-turn conversation.
- Store patient and appointment-request records in PostgreSQL.
- Apply an emergency phrase check before normal conversational processing.
- Demonstrate a deployable FastAPI application with separate database setup, knowledge ingestion, and evaluation steps.

**Intended users**
- Callers/prospective patients trying the fictional practice demonstration.
- Developers and evaluators examining the RAG pipeline, API design, database integration, voice interface, safety guardrail, and deployment.

The application is not connected to a real clinic, clinical record system, pharmacy, appointment calendar, or emergency service.

## 3. Features and scope

### Practice-information Q&A
- Accepts a question through the browser chat interface.
- Embeds the question using Gemini.
- Retrieves similar knowledge chunks from PostgreSQL using pgvector cosine distance.
- Passes retrieved context and recent conversation history to the Groq-hosted LLM.
- Returns a concise response and source metadata where available.
- Uses fallback behaviour when no chunks are retrieved or the LLM response is not considered grounded.

The grounding decision is part of the application logic; it is not independent factual verification.

### Conversational appointment-request capture
The multi-turn workflow can collect:
- New or existing patient status.
- Patient name and phone number, where required.
- Existing-patient lookup using a public patient ID or mobile number.
- Requested appointment date and time.
- Reason for the request.
- Final confirmation of the captured details.

The workflow validates requested dates and times against configured rules, including future dates, weekdays, and a 9:00 AM–5:00 PM window in the Asia/Kolkata time zone.

**Important:** submission creates an appointment request with `pending` status. It does not check live doctor availability, reserve a slot, or confirm an appointment with a real practice. The conversational workflow and the separate appointment API/form are distinct interaction paths.

### Emergency phrase handling
A deterministic phrase/regular-expression check runs before ordinary appointment and RAG processing. It checks configured phrases in categories including chest symptoms, breathing difficulty, loss of consciousness, severe bleeding, stroke symptoms, severe allergic reactions, overdose/poisoning, and self-harm or suicide.

When a configured phrase is detected, the application returns a fixed urgent-help message rather than continuing the normal receptionist flow.

This is a limited software guardrail, not clinical triage. It is not clinically validated; it may miss unrecognised descriptions or flag phrases without understanding context. It must not be relied on to decide whether a situation is medically safe.

### Repeat-prescription conversation demonstration
The application includes a limited conversational flow for capturing repeat-prescription-related information. It does not issue a prescription, authorise medication, contact a pharmacy, or submit a request to a real practice.

### Browser voice interface
- **Speech-to-text:** browser Web Speech API `SpeechRecognition` / `webkitSpeechRecognition`, configured for `en-IN` where supported.
- **Text-to-speech:** browser `speechSynthesis`, using an Indian English voice where available.

Voice capability depends on browser/device support. Speech recognition may use browser/platform services; this project does not host a separate STT service. The interface is not full-duplex and does not implement robust barge-in. It cancels an ongoing utterance before starting another. Text chat remains available independently.

## 4. High-level architecture

```text
Browser (HTML/CSS/JavaScript)
        |
 Text chat or browser speech recognition
        |
    POST /api/chat
        |
      FastAPI
        |
 ConversationService
        |
        +--> Emergency phrase check
        |
        +--> Appointment conversation workflow
        |        |
        |   AppointmentService
        |        |
        |    PostgreSQL
        |
        +--> Repeat-prescription demo flow
        |
        +--> RAG path
                 |
          RetrievalService
                 |
          EmbeddingService
                 |
          Gemini Embeddings
                 |
       PostgreSQL + pgvector
                 |
         Retrieved chunks
                 |
             LLMService
                 |
             Groq API
                 |
          Chat response
                 |
       Browser speech synthesis
```

### Knowledge-question request flow
1. The browser sends a message and session ID to `POST /api/chat`.
2. FastAPI validates the request using the Pydantic schema.
3. `ConversationService` checks emergency phrases and special conversation flows.
4. If no special flow handles the message, recent conversation history is obtained.
5. `RetrievalService` asks `EmbeddingService` to embed the question.
6. PostgreSQL/pgvector compares the query vector with stored vectors using cosine distance.
7. The top retrieved chunks and recent history are passed to `LLMService`.
8. `LLMService` calls Groq and validates the structured response.
9. The API returns the response and source metadata to the browser.
10. The browser displays the answer and may read it aloud using speech synthesis.

### Appointment-request flow
1. The caller expresses an appointment-related intent.
2. `AppointmentConversationService` creates or resumes an in-memory workflow state.
3. It collects and validates required details over multiple turns.
4. It summarises the details and asks for final confirmation.
5. Only after confirmation does `AppointmentService` create the records in a database transaction.
6. The request is stored with `pending` status.

## 5. Technology stack

| Area | Technology | Responsibility |
|---|---|---|
| Backend | FastAPI | HTTP API and frontend serving |
| ASGI server | Uvicorn | Runs FastAPI |
| Language | Python 3.11+ | Application code |
| Configuration | pydantic-settings | Environment-backed settings |
| LLM provider | Groq | Response generation |
| Configured LLM | `openai/gpt-oss-120b` | Conversational responses |
| Embeddings | Google Gemini API | Text embeddings |
| Embedding model | `gemini-embedding-001` | Knowledge/query vectors |
| Vector search | PostgreSQL + pgvector | Stores and searches vectors |
| ORM | SQLAlchemy | Database models and operations |
| Database hosting | Neon PostgreSQL | Hosted PostgreSQL |
| Frontend | HTML, CSS, JavaScript | Chat and voice UI |
| Browser STT/TTS | Web Speech API | Speech recognition and synthesis |
| Testing | pytest, httpx | Automated tests |
| Dependency manager | uv | Dependency installation/lockfile |
| Hosting | Render | Web application deployment |

## 6. RAG pipeline

RAG retrieves practice-specific information before asking the LLM to formulate an answer. The knowledge base is the source of practice-specific facts.

### 6.1 Knowledge ingestion
The ingestion process is separate from application startup.

1. Markdown files are read from the root `knowledge_base/` directory.
2. `chunking_service.py` splits documents into smaller sections.
3. The chunker uses level-two Markdown headings (`##`) as section boundaries.
4. Chunk size is configured at a maximum of 1,000 characters, with approximately 150 characters of overlap.
5. Each chunk is embedded with Gemini using `RETRIEVAL_DOCUMENT`.
6. Text, vector, and metadata are stored in PostgreSQL's `knowledge_chunks` table.

The ingestion script replaces previously stored chunks for the same source within a database transaction. It does not run automatically when the web application starts.

### 6.2 Query-time retrieval
1. The user's question is embedded using the same Gemini model and vector dimension, with `RETRIEVAL_QUERY`.
2. pgvector calculates cosine distance against stored vectors.
3. The closest chunks are returned; the retrieval service's default top-k is 3.
4. Retrieved content is supplied to the LLM with recent conversation history.

The same embedding model and dimensions must be used for ingestion and query-time embedding. If either changes, regenerate the existing knowledge embeddings before relying on the new configuration.

### 6.3 Grounding and retrieval limitations
The application uses retrieved context and an LLM-generated grounding assessment to decide whether to answer or return a fallback. The retrieval implementation does not apply a configured minimum similarity threshold or a separate reranking stage. The LLM's grounding assessment is not independent factual verification.

## 7. Database design

One PostgreSQL database stores application records and RAG vectors. pgvector is an extension within PostgreSQL; the application does **not** use Qdrant.

### `knowledge_chunks`
| Field | Purpose |
|---|---|
| `id` | Chunk record identifier |
| `content` | Chunk text, including heading context |
| `embedding` | Vector representation |
| `source` | Source document identifier/name |
| `category` | Knowledge category |
| `created_at` | Creation timestamp |

### `patients`
| Field | Purpose |
|---|---|
| `id` | Internal numeric database identifier |
| `full_name` | Patient name |
| `phone_number` | Patient phone number |
| `created_at` | Creation timestamp |

The public patient ID is formatted from the numeric database ID using the `DRGP` prefix (for example, `DRGP001`). The database stores the numeric primary key, not the formatted public ID.

**Schema consideration:** the current SQLAlchemy model declares `phone_number` as unique. This constraint should be reviewed against any requirement for multiple family members to share one phone number before claiming that use case is supported by the database.

### `appointments`
| Field | Purpose |
|---|---|
| `id` | Appointment/request identifier |
| `patient_id` | Optional foreign key to the patient |
| `patient_name` | Name snapshot stored with request |
| `phone_number` | Phone snapshot stored with request |
| `appointment_time` | Requested date and time |
| `reason` | Caller-provided reason |
| `status` | Defaults to `pending` |
| `created_at` | Creation timestamp |

### Database initialisation
`scripts/init_db.py` enables the PostgreSQL `vector` extension and creates missing tables from SQLAlchemy metadata. It is not a full migration system: `create_all()` does not automatically alter existing tables to match later model changes.

## 8. Project structure

```text
ai-gp-receptionist/
├── app/
│   ├── api/
│   │   ├── appointments.py
│   │   ├── chat.py
│   │   └── health.py
│   ├── core/
│   │   └── safety.py
│   ├── database/
│   │   ├── connection.py
│   │   └── models.py
│   ├── schemas/
│   │   ├── appointments.py
│   │   └── chat.py
│   ├── services/
│   │   ├── appointment_conversation_service.py
│   │   ├── appointment_service.py
│   │   ├── chunking_service.py
│   │   ├── conversation_service.py
│   │   ├── datetime_parser.py
│   │   ├── embedding_service.py
│   │   ├── llm_service.py
│   │   └── retrieval_service.py
│   ├── config.py
│   └── main.py
├── frontend/
│   ├── index.html
│   ├── css/
│   └── js/
├── knowledge_base/
│   └── *.md
├── scripts/
│   ├── evaluate_conversation.py
│   ├── ingest_knowledge.py
│   ├── init_db.py
│   ├── test_appointment_db.py
│   ├── test_gemini_embedding.py
│   ├── test_llm_api.py
│   └── test_retrieval.py
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
├── render.yaml
├── uv.lock
└── README.md
```

### Responsibilities of the main files

| File | Contribution |
|---|---|
| `app/main.py` | Creates the FastAPI app, mounts static assets, serves the frontend root page, creates shared services, and registers routers. |
| `app/config.py` | Defines environment-backed settings, API keys, model names, embedding dimensions, database URL, and application environment. |
| `app/api/chat.py` | Implements `POST /api/chat`, delegates to `ConversationService`, validates the response, and maps errors to HTTP responses. |
| `app/api/appointments.py` | Exposes appointment-related API endpoints. |
| `app/api/health.py` | Exposes the health endpoint used by Render. |
| `app/core/safety.py` | Implements deterministic emergency phrase detection and the fixed urgent-help response. |
| `app/database/connection.py` | Configures the SQLAlchemy engine, session factory, and database dependency. |
| `app/database/models.py` | Defines `KnowledgeChunk`, `Patient`, and `Appointment` models. |
| `app/schemas/chat.py` | Defines chat request/response validation and source metadata. |
| `app/schemas/appointments.py` | Defines appointment API schemas. |
| `app/services/conversation_service.py` | Orchestrates emergency checks, special flows, RAG, LLM generation, history, and response assembly. |
| `app/services/appointment_conversation_service.py` | Manages the multi-turn appointment-request state machine. |
| `app/services/appointment_service.py` | Performs patient lookup and appointment-request database operations. |
| `app/services/datetime_parser.py` | Parses natural-language date/time input for the appointment workflow. |
| `app/services/chunking_service.py` | Splits Markdown knowledge documents into overlapping chunks. |
| `app/services/embedding_service.py` | Calls Gemini for document/query embeddings and validates vector dimensions. |
| `app/services/retrieval_service.py` | Searches stored vectors using pgvector cosine distance. |
| `app/services/llm_service.py` | Builds the receptionist prompt, calls Groq, validates structured output, and applies fallback behaviour. |

Other directories: `frontend/` contains browser assets; `knowledge_base/` contains practice-information Markdown files; `scripts/` contains setup, ingestion, evaluation, and diagnostic utilities; `tests/` contains automated tests.

## 9. Local setup

### Prerequisites
- Python 3.11 or later.
- `uv` installed.
- Groq API key.
- Gemini API key with embedding API access.
- PostgreSQL database with permission to enable/use pgvector. Neon PostgreSQL can be used.

### 9.1 Clone the repository

```bash
git clone https://github.com/Parinita-Jain/ai-gp-receptionist.git
cd ai-gp-receptionist
```

### 9.2 Create a virtual environment

```bash
uv venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 9.3 Install dependencies

```bash
uv sync --dev
```

This installs project and development dependencies using the project configuration and lockfile.

### 9.4 Configure environment variables

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Edit `.env` and provide your own values:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

GEMINI_API_KEY=your_gemini_api_key
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSIONS=768

DATABASE_URL=your_postgresql_connection_string

APP_ENV=development
```

The three required secrets are `GROQ_API_KEY`, `GEMINI_API_KEY`, and `DATABASE_URL`. The other settings have defaults shown above. Variable names are case-sensitive. Never commit `.env`, credentials, or real patient information.

### 9.5 Initialise the database

After configuring `DATABASE_URL`:

```bash
uv run python scripts/init_db.py
```

The database user must have the required permissions. This creates missing tables and enables pgvector; it does not ingest documents or migrate existing schemas.

### 9.6 Ingest knowledge documents

Place Markdown files in the root `knowledge_base/` directory, then run:

```bash
uv run python scripts/ingest_knowledge.py
```

Run ingestion again when source knowledge files change. This is a separate step from application startup.

### 9.7 Start the application

```bash
uv run uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in a browser. FastAPI serves the frontend at `/` and its static assets under `/static`.

### Useful endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Browser application |
| `POST /api/chat` | Conversational chat endpoint |
| `/api/appointments` | Appointment API routes |
| `GET /health` | Health check |

For exact request and response fields, see `app/schemas/` and the API router files.

## 10. Testing and evaluation

Run the automated test suite:

```bash
uv run pytest
```

Run the predefined conversation evaluation:

```bash
uv run python scripts/evaluate_conversation.py
```

The evaluator checks a small set of predefined scenarios, including practice-information questions, unsupported requests, medical-advice refusals, and emergency phrase handling.

Interpret results carefully:
- A pass means the predefined case matched its expected result.
- It does not establish overall answer accuracy, clinical safety, or production readiness.
- The evaluator is not an independent LLM-as-judge system.
- Its latency measurements cover backend processing performed by the evaluator, not end-to-end voice latency including browser STT and TTS.

Optional diagnostic scripts:

```bash
uv run python scripts/test_gemini_embedding.py
uv run python scripts/test_llm_api.py
uv run python scripts/test_retrieval.py
uv run python scripts/test_appointment_db.py
```

Check each script before running it against a shared or production database.

## 11. Render deployment

The repository includes `render.yaml` with the following configuration:

| Setting | Value |
|---|---|
| Service | `ai-gp-receptionist` |
| Runtime | Python |
| Plan | Free |
| Build command | `pip install uv && uv sync --frozen` |
| Start command | `uv run uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health check | `/health` |
| `APP_ENV` | `production` |

### Deployment steps
1. Push the repository to the connected GitHub repository.
2. Create/configure a Render Blueprint or web service using `render.yaml`.
3. Set `GROQ_API_KEY`, `GEMINI_API_KEY`, and `DATABASE_URL` as secret environment values in Render.
4. Confirm the non-secret model and environment settings.
5. Deploy and check the `/health` endpoint.
6. Initialise the hosted database and ingest the knowledge base as separate operational steps, using the deployed environment's credentials.

Database initialisation and knowledge ingestion are not performed automatically by `app.main` at startup. Complete them for the target database before expecting RAG answers or appointment persistence to work. The configured free hosting plan may have cold starts, resource limits, or availability constraints.

## 12. Known limitations

1. **Fictional practice:** not connected to a real GP practice.
2. **No confirmed booking:** creates pending requests; does not reserve or confirm slots.
3. **In-memory state:** conversation history, caller-name context, and appointment workflow state can be lost on restart and are not shared across multiple processes/instances.
4. **No distributed session store:** no Redis-backed or database-backed multi-instance session persistence.
5. **Phrase-based emergency detection:** limited deterministic guardrail, not clinically validated triage.
6. **No clinical advice:** not intended to diagnose, recommend treatment, or advise medication dosage.
7. **Repeat prescription demo only:** no prescription is issued or sent to a pharmacy/practice.
8. **Browser-dependent voice:** STT/TTS support and behaviour depend on browser/device.
9. **No robust barge-in:** not a full-duplex voice agent.
10. **RAG limitations:** top-k vector retrieval without a configured similarity threshold or separate reranker; LLM grounding is not independent verification.
11. **Shared phone-number constraint:** the current patient model declares phone number unique; review this against any family-member shared-number requirement.
12. **No migration framework:** SQLAlchemy `create_all()` does not update existing table constraints.
13. **No production compliance claim:** real healthcare deployment would require appropriate authentication, authorisation, consent, auditability, privacy controls, clinical governance, and regulatory/legal review.

## 13. Potential future improvements

- Persist chat and workflow state in PostgreSQL or Redis.
- Add robust multi-instance session management and concurrency controls.
- Introduce Alembic database migrations.
- Review patient phone-number uniqueness and implement a tested family-member data model.
- Integrate a real appointment calendar and staff approval/confirmation workflow.
- Add authenticated staff review of pending requests.
- Evaluate retrieval quality and consider a similarity threshold or reranking.
- Add multi-turn workflow, voice, concurrency, and regression tests.
- Add retries, timeouts, rate-limit handling, and observability for external AI services.
- Improve voice latency and interruption handling; evaluate dedicated STT/TTS services if needed.
- Expand accessibility, multilingual support, and browser compatibility testing.
- Complete security, privacy, clinical safety, and regulatory assessments before real-world use.

## 14. Security and responsible use

- Never commit `.env` or expose API keys in source code, logs, screenshots, or issue reports.
- Use fictional test data only.
- Restrict database access and rotate credentials if exposed.
- Do not use this demonstration to make clinical decisions or delay urgent medical care.
- Do not deploy for real patient use without appropriate security, privacy, clinical, operational, and legal review.

## 15. License

No license is specified in the repository at present. Unless a license is added, the code should not be assumed to be available for unrestricted reuse.
