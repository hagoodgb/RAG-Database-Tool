# RAG Database Tool — AI-Powered Database Interface

Query any SQLite database in plain English. Ask questions, get accurate answers — no SQL knowledge required.

Rag Database Tool connects a database to a large language model (LLM) using a technique called Retrieval-Augmented Generation (RAG). Instead of the AI guessing or making things up, it queries the actual database before every response and grounds its answer entirely in verified data. If the information isn't there, it says so.

---

## Supported Platforms

- ✅ Linux
- ✅ Windows
- ⚠️ macOS (untested)

## What it does

- **Natural language queries** — ask questions like "which films won the Palme d'Or?" or "who directed the longest film?" and get plain English answers drawn directly from the database
- **Zero hallucination design** — the AI is explicitly instructed never to invent information, and every answer is backed by real SQL query results run against the live database
- **Two AI backends** — connect to a locally-running model via [Ollama](https://ollama.com) (free, private, runs on your machine) or to powerful cloud models via [OpenRouter](https://openrouter.ai) (requires a free API key)
- **Built-in database browser** — browse tables and run your own SQL queries in a side panel without leaving the app
- **Swap any database** — the system is schema-agnostic; replace the database file and rebuild the index and it works on anything

---

## How it works (technical overview)

When you ask a question, the system runs a four-step pipeline before the AI writes a single word:

**Step 1 — Keyword grounding**

- The system reads your database schema at startup and generates simple lookup queries for each table. When your question contains keywords that match table or column names, those tables are queried immediately and the results are injected into the AI's context as verified facts.

**Step 2 — Text-to-SQL**

- For complex questions that require joining multiple tables, the AI is first asked (in a separate fast call) to write a SQL query that answers your question. That query is executed against the real database, and the results are added to the context. This is what allows questions like "which directors won awards at Cannes?" to work correctly — the AI writes the JOIN, the database runs it, and the AI then answers from the output rather than from memory.

**Step 3 — Semantic retrieval (RAG)**

- The database is also stored as a searchable vector index (a numerical representation of meaning). When you ask a question, the system finds the most semantically relevant records — even if they don't contain the exact keywords you used — and adds those as additional context.

**Step 4 — Answer generation**

- Only now does the AI write a response. It receives the verified SQL results from Steps 1 and 2, the semantic context from Step 3, the full database schema, and strict instructions to only answer from what it has been given. The response streams back token by token so you see it as it's written.

The result is an AI that behaves more like a database analyst than a chatbot — it checks the data first, then speaks.

---

## Architecture
```
User Query
    ↓
[ Keyword Grounding ]  →  direct SQL on matching tables  ─────┐
    ↓                                                          │
[ Text-to-SQL ]        →  LLM writes JOIN query → execute  ───┤
    ↓                                                          │
[ RAG Retrieval ]      →  semantic search → ChromaDB  ────────┤
    ↓                                                          ↓
[ FastAPI ]  ──────────────────────────────►  [ Verified Context ]
                                                       ↓
                                         [ Ollama / OpenRouter ]
                                                       ↓
                                              [ Streamed Answer ]
                                                       ↓
                                                [ Web GUI ]
```
---

## Requirements

- Python 3.12 (more recent versions such as Python 3.13 and Python 3.14 may not be supported)
- An internet connection (for downloading the embedding model on first run — about 90MB, cached permanently after that)
- Either:
  - **Ollama** installed and running locally (free, no account needed), or
  - An **OpenRouter** API key (free tier available at openrouter.ai)

### Windows-specific requirements

Some Python dependencies (specifically `chroma-hnswlib`) may need to be compiled during installation.

Before installing the Python dependencies, install:

- Microsoft Visual Studio Build Tools 2022
  - Select the **Desktop development with C++** workload
  - Include:
    - MSVC v143 (or newer) C++ build tools
    - Windows 10/11 SDK

> **Note:** Installing only the Microsoft Visual C++ Redistributable is **not sufficient**. The Build Tools are required to compile native Python extensions.

Future releases will include a Docker image and standalone executable to simplify installation.

---

## Installation

### 1. Download or clone the project

Place the project folder somewhere on your computer. Open a terminal and navigate into it:

```
cd path/to/RAG Database
```

### 2. Create a virtual environment (Recommended)

A virtual environment keeps the project's dependencies isolated from the rest of your system:

```
python -m venv .venv
```

Or using uv:
```
uv venv
```

Then activate it:

- **Mac / Linux:**
  ```
  source .venv/bin/activate
  ```
- **Windows:**
  ```
  .venv\Scripts\activate
  ```
Note: Activate the virtual environment using the above command each time before running the program.

### 3. Install dependencies

```
pip install -r requirements.txt
```

This installs FastAPI (the web server), ChromaDB (the vector database), sentence-transformers (the embedding model), and all other required libraries. It may take a minute or two.

### 4. Create the database

The included sample database is a film festival awards dataset covering 30 international art-house films, 20 directors, 10 festivals, and 32 award records. To create it:

```
python data/seed.py
```

This creates `data/sample.db`. You can verify it worked by checking that the file now exists.

### 5. (Optional) Configure environment variables

Copy the example environment file and edit it if you want to set a default AI provider or model:

```
cp .env.example .env
```

Open `.env` in any text editor. The defaults work fine if you plan to configure everything from the GUI.

---

## Running the app

Start the server from the project root with your virtual environment active:

```
uvicorn backend.main:app --reload
```

Or use the provided start files for ease of use --

MacOS/Linux:
```
start.sh
```
Windows: 
```
start.bat
```

Then open your browser and go to:

```
http://localhost:8000
```

The `--reload` flag makes the server automatically restart when you edit any Python file, which is useful during development. For a more stable production-style run, omit it.

To stop the server, press `Ctrl + C` in the terminal.

---

## First-time setup in the browser

When you first open the app, follow these steps in the sidebar on the left:

**1. Connect an AI model**

*Using Ollama (local):*

Make sure Ollama is running (`ollama serve` in a separate terminal if needed). The sidebar will show "connected" with a green dot and list your available models. Select one. Note: 13b and larger models are recommended, as very small 7b/8b models can struggle with the SQL queries.

*Using OpenRouter (cloud):*

Click "OpenRouter" in the provider toggle, paste your API key into the field, and click Connect. Free models are marked with a star. For best results on complex queries, a larger model (70B+) is recommended.

**2. Build the vector index**

Click "Build Index" in the sidebar. A progress log will appear showing the indexing steps. This takes 20–60 seconds on first run while the embedding model is downloaded and the database is processed. On every subsequent run it completes in seconds.

Once the badge in the top-left changes from "not indexed" to "indexed", the system is ready.

**3. Ask a question**

Click one of the example chips on the welcome screen, or type your own question in the text bar at the bottom and press Enter. The assistant will show its working steps while processing, then stream its answer.

---

## Using the database browser

Click "Open DB Browser" at the bottom of the sidebar to open a panel on the right.

- **Browse tab** — click any table name to see its contents in a scrollable table
- **SQL tab** — write and run your own SQL SELECT queries directly against the database. Results appear immediately. Mutating queries (INSERT, UPDATE, DELETE) are blocked for safety.

---

## Swapping to a different database

RAG Database Tool is designed to work with any SQLite database. To use your own data:

1. Replace `data/seed.py` with a script that creates and populates your own tables. The existing seed file is a useful template to follow.
2. Run `python data/seed.py` from the project root to generate the new `data/sample.db`.
3. In the browser, click "↺ Rebuild" in the sidebar to regenerate the vector index for the new schema.

No other code changes are needed. The system reads the schema at runtime and adapts automatically.

The only cosmetic thing to update is the example query chips on the welcome screen, which are plain text buttons in `frontend/index.html`.

---

## Troubleshooting

**"Cannot connect to Ollama"**

- Run `ollama serve` in a separate terminal window and refresh the page. If Ollama is already running, check that it's on the default port 11434 — or update `OLLAMA_BASE_URL` in your `.env` file.

**The index build completes but shows 0 documents**

- This usually means `data/sample.db` doesn't exist. Run `python data/seed.py` and then try rebuilding.

**The AI says "I don't have that information" when the data exists**

- Click "↺ Rebuild" in the sidebar to refresh the vector index. This can happen if the database was updated after the index was last built.

**The app loads but the sidebar shows errors**

- Make sure you activated the virtual environment before starting the app.

---

## Included sample dataset

The default database is a hand-curated film festival awards dataset, chosen because it has rich relationships across multiple tables that make for interesting natural language queries.

| Table | Rows | Contents |
|---|---|---|
| films | 30 | International art-house cinema, 1950–2021 |
| directors | 20 | Auteurs from 12 countries |
| festivals | 10 | Cannes, Venice, Berlin, Toronto, Sundance, and more |
| awards | 32 | Festival nominations and wins |
| actors | 20 | International cast members |
| film_cast | 21 | Film and actor relationships with roles |

Some things worth trying:

- Which films won the Palme d'Or at Cannes?
- What is the longest film in the database?
- Show me all films from France
- Which director has the most award wins?
- List all films that featured actors from Japan
- What films were nominated but did not win at Venice?
