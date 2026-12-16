# NexusAI Assistant

**A Three-Tier Hybrid Conversational AI and Multi-Page Document Retrieval-Augmented Generation (RAG) Platform**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://nexusai-assistant.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web_Framework-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Groq](https://img.shields.io/badge/Groq-LPU_Inference-F55036?style=for-the-badge)](https://groq.com/)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini_API-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)

---

## Executive Summary

**NexusAI Assistant** is a full-stack conversational AI and document intelligence web application built with **Python, Flask, Scikit-Learn, Groq LPU (`groq`), and the Google Gemini API (`google-genai`)**.

Traditional LLM wrappers forward every prompt blindly to a single cloud model, introducing avoidable network latency, rate-limit failures, and shallow context retrieval on multi-page documents. NexusAI Assistant resolves these bottlenecks through a **deterministic three-tier routing engine** that dynamically classifies intent complexity, splits inference workloads across specialized LLM providers, performs multi-mode document retrieval, and degrades gracefully under upstream outages.

---

## System Architecture

```text
                             ┌─────────────────────┐
                             │     User Query      │
                             └──────────┬──────────┘
                                        │
                                        ▼
                  ┌───────────────────────────────────────────┐
                  │ Tier 1: Deterministic Local NLP Router    │
                  │ (Scikit-Learn TF-IDF + Cosine Similarity) │
                  └─────────────────────┬─────────────────────┘
                                        │
                  ┌─────────────────────┴─────────────────────┐
                  │ Matched (>= 0.62)                         │ Unmatched / Document Query
                  ▼                                           ▼
     ┌─────────────────────────┐          ┌───────────────────────────────────────┐
     │ Instant Local Response  │          │ Adaptive Document RAG Engine          │
     │ (~5–10 ms, Zero Quota)  │          │ • Regex Page & Range Lookup           │
     └─────────────────────────┘          │ • Per-Page Summary Digest (<= 25 pp.) │
                                          │ • Scoped TF-IDF Semantic Retrieval    │
                                          └───────────────────┬───────────────────┘
                                                              │
                                                              ▼
                                          ┌───────────────────────────────────────┐
                                          │ Tier 2: Task-Based Dual-LLM Router    │
                                          │ • General Chat: Groq LPU -> Gemini    │
                                          │ • Document RAG: Gemini -> Groq LPU    │
                                          └───────────────────┬───────────────────┘
                                                              │
                                        ┌─────────────────────┴─────────────────────┐
                                        │ Success                                   │ Upstream Failure / Limit
                                        ▼                                           ▼
                         ┌─────────────────────────────┐         ┌───────────────────────────────────┐
                         │ Grounded Response + Live    │         │ Tier 3: Fault-Tolerant Fallbacks  │
                         │ Provider & Latency Badge    │         │ • Doc Query -> Offline RAG Excerpt│
                         └─────────────────────────────┘         │ • Open Query -> Wikipedia REST API│
                                                                 └───────────────────────────────────┘
```

---

## Core Engineering Architecture

### 1. Tier 1 — Deterministic Local NLP Router (`core/nlp_router.py`)
* **In-Memory Intent Classification:** Fits a Scikit-Learn `TfidfVectorizer` over curated conversational patterns (`data/intents.json`) and evaluates Cosine Similarity at inference time (`threshold = 0.62`).
* **Sub-10ms Zero-Quota Resolution:** Handles routine queries—greetings, system identity, capability inquiries, and local date/time lookups—in **5–10 ms** without external network calls or API token consumption.
* **Anti-Collision Intent Guards:** Enforces token-length bounds and document-keyword exclusions so file-related prompts are never intercepted by local conversational intents.

### 2. Tier 2 — Adaptive RAG & Dual-Provider LLM Engine (`core/rag_engine.py`, `core/llm_client.py`)
* **Streaming Document Ingestion:** Parses `.pdf` and `.txt` uploads in memory via `pypdf` and partitions text into overlapping **180-word chunks** (30-word overlap) to preserve semantic continuity across page and paragraph boundaries.
* **Three-Mode Adaptive Retrieval:**
  1. **Metadata Page & Range Extraction:** Parses explicit page references (e.g., *"page 5"*, *"page 14 to 18"*) via regular expressions (`re`) to retrieve chunks directly by page index.
  2. **Whole-Document Per-Page Digest:** Detects broad summarization intents (*"summarize"*, *"overview"*, *"key points"*) and samples a compact excerpt from **every page** (up to 25 pages) to guarantee full-document coverage.
  3. **Scoped Semantic Q&A:** Ranks chunks via stop-word-filtered TF-IDF Cosine Similarity (`score > 0.05`) and injects page-cited excerpts strictly when relevant.
* **Task-Based Dual-LLM Routing & Circuit Breaker:**
  * **General Knowledge & Chat:** Prioritizes **Groq LPU** (`openai/gpt-oss-20b` → `openai/gpt-oss-120b`) for sub-second token generation, failing over automatically to **Google Gemini** (`gemini-3.8-flash` → `gemini-3.5-flash-lite`).
  * **Document RAG Workloads:** Prioritizes **Google Gemini** to leverage its large context window across multi-page documents, with automatic failover to **Groq LPU** under rate limits (`429`) or `10s` fail-fast timeouts.
* **Session Context Isolation:** Maintains a bounded conversational sliding window in Flask sessions and clears stale history automatically upon new document uploads to prevent cross-file context bleed.

### 3. Tier 3 — Offline RAG Rescue & Keyless Web Fallback (`app.py`, `core/web_fallback.py`)
* **Offline RAG Excerpt Rescue:** If both cloud LLM providers are unreachable during a document query, NexusAI returns the highest-scoring local document passage directly with its source page citation.
* **Zero-Key Wikipedia Fallback:** For open-domain queries when Tier 2 providers are unavailable, the router queries the public Wikipedia REST API to return concise, factual summaries without requiring API credentials.

---

## Key Features

* **Real-Time Routing Telemetry:** Displays an interactive diagnostic pill on every response detailing the active execution tier, resolved model provider (e.g., `Tier 1: Local NLP`, `Tier 2: Groq (gpt-oss-20b)`, `Tier 2: Gemini (gemini-3.5-flash-lite) + RAG (18 chunks)`), similarity confidence score, and end-to-end latency (`ms`).
* **Full-Document Multi-Page Summaries:** Eliminates narrow keyword blind spots on long PDFs by combining per-page digest sampling with exact page-range queries.
* **Zero-Cold-Start Keep-Alive Diagnostic:** Exposes a lightweight `GET /health` endpoint (`200 OK`) for external uptime monitors to keep cloud instances warm.
* **Rich Markdown Rendering:** Formats headings, tables, lists, and syntax-highlighted code blocks cleanly in the browser via `marked.js`, paired with one-click evaluation prompt chips.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Server** | Python 3, Flask, Gunicorn, Python-Dotenv |
| **Machine Learning & NLP** | Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`), NumPy, Regex (`re`) |
| **Generative AI & Document Parsing** | Groq Python SDK (`groq`), Google GenAI SDK (`google-genai`), PyPDF (`pypdf`) |
| **Frontend & UI** | HTML5, CSS3, Vanilla JavaScript, Marked.js |
| **Deployment & Hosting** | Render Cloud Web Service (Linux / Gunicorn) |

---

## Repository Structure

```text
nexusai-assistant/
├── app.py                  # Flask application, 3-tier routing controller, /health, & session state
├── core/
│   ├── nlp_router.py       # Tier 1: TF-IDF intent classifier with anti-collision guards
│   ├── rag_engine.py       # PDF/TXT ingestion, per-page summary digest, page-range & TF-IDF search
│   ├── llm_client.py       # Tier 2: Task-based Groq LPU & Google Gemini failover client
│   └── web_fallback.py     # Tier 3: Zero-key Wikipedia REST API fallback handler
├── data/
│   └── intents.json        # Training patterns and response templates for Tier 1 intents
├── templates/
│   └── index.html          # Responsive chat interface, Markdown parser, & quick-action chips
├── static/
│   └── style.css           # Dark-mode styling, custom scrollbars, & telemetry pill badges
├── requirements.txt        # Pinned Python dependencies
├── Procfile                # Production Gunicorn process definition (`web: gunicorn app:app`)
└── .gitignore              # Excludes `.env`, virtual environments, and bytecode caches
```

---

## API Reference

| Method | Endpoint | Request Payload | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Renders the NexusAI web interface and initializes session memory. |
| `GET` | `/health` | — | Returns `{"status": "awake"}` (`200 OK`) for automated uptime pings. |
| `POST` | `/upload` | `multipart/form-data` (`file`) | Ingests a `.pdf` or `.txt` document, resets session history, and returns chunk count. |
| `POST` | `/chat` | `{"message": "<query>"}` | Runs the 3-tier routing pipeline and returns `reply`, `tier`, `confidence`, and `latency_ms`. |

---

## Local Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/Himani0107/nexusai-assistant.git](https://github.com/Himani0107/nexusai-assistant.git)
cd nexusai-assistant
```

### 2. Create & Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_google_gemini_api_key_here
FLASK_SECRET_KEY=your_random_secret_key_here
```

### 5. Run the Application
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## Cloud Deployment (Render)

1. Push the repository to GitHub (ensure `.env` is ignored via `.gitignore`).
2. In **Render**, create a **New → Web Service** linked to your repository:
   * **Runtime:** `Python 3`
   * **Build Command:** `pip install -r requirements.txt`
   * **Start Command:** `gunicorn app:app`
3. Under **Environment**, configure `GROQ_API_KEY`, `GEMINI_API_KEY`, and `FLASK_SECRET_KEY`.
4. *(Recommended)* Configure an HTTP monitor (e.g., UptimeRobot or cron-job.org) to ping `https://nexusai-assistant.onrender.com/health` every 10 minutes to eliminate cold-start latency.

---

## Author

**Himani Goel**  
B.Tech in Artificial Intelligence and Data Engineering (AIDE)  
Indian Institute of Information Technology Kota (IIIT Kota)  
