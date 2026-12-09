# NovaCorp Employee Portal

NovaCorp Employee Portal is a Streamlit prototype for employee self-service. It combines a conversational assistant with company policy documents, employee records, HR request workflows, and optional public web search. The sample employee and policy data are synthetic.

The application uses a small routing agent to send each question to the right source. Policy questions use hybrid document retrieval; questions about employee or transaction records use constrained SQL; leave and expense requests use a confirmation-gated action flow; and questions about public information can use an external search provider.

## Architecture

```mermaid
flowchart TD
    User[Employee or HR user] --> UI[Streamlit portal<br/>app.py]
    UI --> Auth[SQLite login<br/>bcrypt password check]
    Auth --> Session[Session profile and chat history]
    Session --> Agent[RAGAgent<br/>condense follow-up and route]

    Agent -->|POLICY or SQL| Hybrid[Role-filtered hybrid retrieval]
    Agent -->|SQL| SQL[Generate, validate, and run read-only SQL]
    Agent -->|WEB_SEARCH| Web[Optional Tavily or Serper search]
    Agent -->|ACTION| Propose[Parse and validate HR action]

    Hybrid --> Context[Retrieved context]
    SQL --> Context
    Web --> Context
    Session --> Prompt[Answer prompt with employee profile and chat history]
    Context --> Prompt
    Prompt --> LLM[Gemini 2.5 Flash<br/>Ollama fallback]
    LLM --> Answer[Answer with source badges]
    Answer --> UI

    Propose --> Pending[Pending action summary]
    Pending --> Confirm{Confirm or cancel}
    Confirm -->|Confirm| Write[Fixed parameterized SQLite write]
    Confirm -->|Cancel| UI
    Write --> UI
```

### A request from sign-in to answer

1. **Authentication:** The user signs in with an employee ID and password. `src/auth.py` checks the bcrypt hash in SQLite and returns the employee profile without its password hash. The department name `Human Resources` determines whether the session has the `hr` or `employee` access level.
2. **Conversation context:** Each signed-in session has its own `RAGAgent`. When a conversation already has history, the agent asks the model to rewrite the latest message as a standalone question. It keeps up to 20 prior messages for follow-up handling.
3. **Routing:** The model chooses one of four routes: `POLICY`, `SQL`, `ACTION`, or `WEB_SEARCH`. If routing fails or returns an unknown route, the agent falls back to `POLICY`.
4. **Context gathering:** Policy and SQL routes use role-filtered hybrid retrieval; SQL results are added to that context. `WEB_SEARCH` uses public search results without also querying the internal policy index. The action route prepares a pending action and returns it to the interface for review.
5. **Answer and sources:** The answer chain combines the current question, recent conversation, the signed-in employee profile, and retrieved context. The UI displays source badges and, for SQL requests, the generated query in an expander.

## Retrieval and document ingestion

`src/ingestion.py` converts the PDFs in `data/documents/` into chunks with source, page, access-level, and extraction-method metadata.

- Pages with at least 40 selectable characters are treated as text pages. `pdfplumber` extracts tables as row groups with repeated headers; table text is removed from the prose extraction to avoid indexing it twice.
- Pages with less selectable text are rendered at 200 DPI and passed through RapidOCR. OCR text and prose use 1,000-character chunks with 200-character overlap.
- The pipeline also indexes the operational facts in `KNOWLEDGE_SEED` from `src/database.py`.
- `salary_bands_report.pdf` and `scanned_hr_audit_memo_2026.pdf` are marked `hr_only`. Other PDFs default to `public`; add new restricted documents to `HR_ONLY_DOCUMENTS` in `src/ingestion.py` before indexing them.

`scripts/build_vectorstore.py` rebuilds the persistent Chroma collection in `chroma_db/` using Gemini embeddings (`models/gemini-embedding-001`). Rebuilding resets the collection and embeds documents in batches. At runtime, `src/retriever.py` combines Chroma semantic search and BM25 lexical search, taking up to five results from each and merging their ranks with reciprocal rank fusion (equal weights; RRF constant 60). BM25 uses case-folded, Unicode-normalized tokenization; the fused list is limited to five results. If a Google API key is unavailable, or semantic retrieval fails, the retriever uses BM25 results alone.

## Data and access controls

The local SQLite database is `data/employees.db`. It contains an `employees` table and four transaction tables: `expense_claims`, `leave_requests`, `payroll_history`, and `training_enrollments`. The transaction tables are created and seeded by `ensure_transactional_tables()` when the app starts (and during database initialization).

| Capability | Employee access | HR access |
| --- | --- | --- |
| Policy documents | Public documents | Public and `hr_only` documents |
| SQL lookups | One approved table per query, scoped to the signed-in employee | One approved table per query; company-wide lookup is allowed |
| HR actions | Submit leave requests and expense claims | Submit requests and review/approve or reject leave requests and expense claims |

SQL is generated by the model, then checked before execution. The validator permits one `SELECT` from one approved table, checks referenced columns, rejects writes, joins, subqueries, and unsupported syntax, and executes against SQLite in read-only mode. Employee queries must include the employee ID scope (`employees.id` or the transaction table's `employee_id`); `OR` and `NOT` are rejected for employee queries so the scope cannot be negated or bypassed. Arithmetic expressions are allowed while wildcard selection remains blocked. HR query output is capped at 100 rows. If a generated query fails validation or execution, the tool asks for one corrected query; if SQL generation itself fails, it returns an error without executing a query.

For actions, the model extracts a JSON proposal; application code validates its fields and permissions without writing to the database. Leave-request days must match the inclusive date range. Before presenting an HR review action, the app checks that the record exists, is still `Pending`, and belongs to someone other than the reviewing HR user; these conditions are checked again when the action executes. Only the confirmation button executes a fixed, parameterized `INSERT` or `UPDATE`. Supported employee submissions are leave requests and expense claims. HR users can also approve or reject these requests.

## Models and optional services

| Purpose | Default | Configuration |
| --- | --- | --- |
| Chat, routing, SQL generation, and action extraction | Gemini 2.5 Flash | `GOOGLE_API_KEY` |
| Chat fallback | Local Ollama `llama3.2` | Install and run Ollama; optionally set `OLLAMA_MODEL` |
| Document embeddings | Gemini `gemini-embedding-001` | `GOOGLE_API_KEY` (required to build the vector store) |
| Public web search | Tavily, or Serper if Tavily is not configured | `TAVILY_API_KEY` or `SERPER_API_KEY` |

Without `GOOGLE_API_KEY`, chat selects Ollama directly and retrieval uses BM25 only. The vector store still needs to exist; its initial build requires the Google key. Web search is skipped when neither search key is configured. If both search keys are set, Tavily is used.

## Run locally

Requirements: Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux), then install dependencies and configure the model key:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY`, then build the local Chroma index and start the app:

```bash
cp .env.example .env
# Edit .env and add your Google API key
python scripts/build_vectorstore.py
streamlit run app.py
```

The repository includes a sample SQLite database, workbook, and policy PDFs. The vector index is generated locally and is not tracked. To regenerate the synthetic employee data and database, run:

```bash
python scripts/generate_employees.py
python scripts/init_db.py
```

To regenerate the policy PDFs before rebuilding the index, run:

```bash
python scripts/generate_documents.py
python scripts/build_vectorstore.py
```

`generate_employees.py` overwrites `data/employees.xlsx`; `init_db.py` recreates the employee table from that workbook. The workbook contains generated demo passwords for the synthetic accounts and can be used to find a login ID and password.

## Project layout

| Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit login, profile sidebar, chat, source display, and action confirmation UI |
| `src/agent.py` | Follow-up condensation, four-way routing, answer composition, and citation formatting |
| `src/retriever.py` | Chroma persistence, Gemini embeddings, BM25, access filtering, and rank fusion |
| `src/ingestion.py` | PDF text/table extraction, OCR, chunking, and document metadata |
| `src/sql_tool.py` | SQL generation, validation, read-only execution, and result documents |
| `src/action_tool.py` | HR action parsing, validation, pending actions, and confirmed writes |
| `src/auth.py`, `src/database.py` | Password authentication, access-level mapping, SQLite setup, and seed data |
| `src/llm.py`, `src/config.py` | Model setup, fallback behavior, and repository data paths |
| `src/web_search_tool.py` | Optional Tavily and Serper adapters |
| `scripts/` | Synthetic data generation, database/index setup, and retrieval/RAG evaluation |
| `tests/` | Tests for retrieval, ingestion, SQL safety, routing, database setup, RBAC, and actions |
| `reports/` | Retrieval baseline and evaluation artifacts |

## Scope

This project is a local prototype built around synthetic records and a single SQLite database. The generated workbook includes demo passwords in plaintext so users can sign in; do not replace the synthetic records with real employee information or use this setup as a production identity or HR system.
