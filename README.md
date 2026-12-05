# RAG Database Tool — AI-Powered Database Interface

[![CI](https://github.com/hagoodgb/RAG-Database-Tool/actions/workflows/ci.yml/badge.svg)](https://github.com/hagoodgb/RAG-Database-Tool/actions/workflows/ci.yml)

Query any SQLite database in plain English. Ask questions, get accurate answers — no SQL knowledge required.

Rag Database Tool connects a database to a large language model (LLM) using a technique called Retrieval-Augmented Generation (RAG). Instead of the AI guessing or making things up, it queries the actual database before every response and grounds its answer entirely in verified data. If the information isn't there, it says so.

---

## Supported Platforms

- ✅ Linux
- ✅ Windows
- ⚠️ macOS (untested)

CI runs the test suite on Linux only.

## What it does

- **Natural language queries** — ask questions like "which films won the Palme d'Or?" or "who directed the longest film?" and get plain English answers drawn directly from the database
- **Grounded answers** — the AI is instructed to answer only from data it was given and to say so when the database doesn't have the answer. The data comes from real queries run against the live database, and the query behind an answer is shown so you can check it. No LLM setup can guarantee it never errs, which is why the project ships a [way to measure it](#evaluating-answer-quality)
- **Two AI backends** — connect to a locally-running model via [Ollama](https://ollama.com) (free, private, runs on your machine) or to powerful cloud models via [OpenRouter](https://openrouter.ai) (requires a free API key)
- **Built-in database browser** — browse tables and run your own SQL queries in a side panel without leaving the app
- **Swap any database** — the system is schema-agnostic; point it at any SQLite file and rebuild the index. Tables, relationships and even the example questions are discovered at runtime
- **Optional MCP server** — expose the same database, read-only, to MCP clients such as Claude Desktop or Claude Code ([details](#using-it-from-an-mcp-client-optional))
- **Tested and measured** — an automated test suite that runs in CI, plus an eval set that scores real models on SQL correctness, answer accuracy and groundedness, with token and cost reporting

---

## How it works (technical overview)

When you ask a question, the system runs a four-step pipeline before the AI writes a single word:

**Step 1 — Keyword grounding**

- The question is checked against the table names in your database (singular or plural, so "award" finds the `awards` table). Each matching table, up to three, has its first rows queried and injected into the AI's context as verified facts. A column name on its own ("year", "name") only counts when the question also contains a cue such as a superlative ("longest"), an aggregate ("average", "total") or a year. This step needs no LLM and works from the live schema, so it adapts to whatever database you load. The data injected is capped (50 rows per table and 12,000 characters per question), and a table that was cut off is labelled as a partial sample so the AI doesn't mistake it for the whole table.

**Step 2 — Text-to-SQL**

- For complex questions that require joining multiple tables, the AI is first asked (in a separate fast call) to write a SQL query that answers your question. That query is executed against the real database, and the results are added to the context. This is what allows questions like "which directors won awards at Cannes?" to work correctly — the AI writes the JOIN, the database runs it, and the AI then answers from the output rather than from memory. If the query fails or returns nothing, the model is shown the error and gets one more try. Low-cardinality text columns are shown to the model with their possible values (for example `result` is `'Winner'` or `'Nominee'`), so it doesn't guess spellings. Under every answer, a "SQL used" note shows the query that ran, plus what went wrong on any earlier attempt, so you can check it yourself.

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

### Project layout

```
backend/
  main.py           FastAPI app and API routes
  ai_connector.py   keyword grounding, Text-to-SQL, prompt assembly, streaming, token/cost accounting
  rag.py            vector index (ChromaDB): build and search
  database.py       read-only SQLite access, schema introspection, the SQL safety guard
  security.py       access token and local-only checks
  examples.py       example questions generated from the schema
  config.py         settings (.env)
  mcp_server.py     optional MCP server (a second entry point)
frontend/           the web UI (plain HTML, CSS and JavaScript)
data/               seed scripts: seed.py (film festival sample), seed_hr.py (HR test database)
evals/              the eval set (cases.json), its scoring rules and runner
tests/              the pytest suite that CI runs
.github/workflows/  CI configuration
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

### 5. Configure (optional)

The defaults work out of the box with a local Ollama install, so you can skip this step. To change settings or store an OpenRouter API key, copy the template and edit the copy:

```
cp .env.example .env
```

On Windows, use `copy .env.example .env`.

`.env.example` lists every setting with a comment. `.env` is ignored by git, so your key is never committed.

Settings are read from these places, and later ones override earlier ones:

1. `.env` in the project root
2. `~/.config/rag-db/.env` (optional — handy for keeping a key outside the project folder, e.g. if you share the folder with other tools)
3. Real environment variables, such as `export OPENROUTER_API_KEY=...`

You can also paste an OpenRouter key into the web UI each session instead of saving it anywhere.


---

## Running the app

Start the server from the project root with your virtual environment active:

```
python -m backend.main
```

Or use the provided start files, which run the same command --

MacOS/Linux:
```
./start.sh
```
Windows: 
```
start.bat
```

Then open your browser and go to:

```
http://localhost:8000
```

While developing, set `DEBUG=true` in `.env` and the server restarts automatically whenever you edit a Python file. Leave it off (the default) for normal use.

`python -m backend.main` reads `HOST` and `PORT` from your configuration (see [Configure](#5-configure-optional)). Running `uvicorn backend.main:app --reload` directly also works, but it ignores those two settings and always uses `127.0.0.1:8000` unless you pass `--host`/`--port` yourself.

### Network access and security

By default the app is **local-only**: it listens on `127.0.0.1`, and the API rejects requests that don't come from this machine under a `localhost`/`127.0.0.1` address. That last check also protects you from malicious web pages that try to reach a local server through DNS tricks.

To use it from another device (a phone, a second computer), set both of these in `.env`:

```
HOST=0.0.0.0
API_TOKEN=<a long random string>
```

Generate a token with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. The server refuses to start with `HOST=0.0.0.0` and no token. Every `/api` request must then send `Authorization: Bearer <token>`; the web UI shows an "Access Token" box on first visit and remembers the token in your browser. Open the app at the machine's address, e.g. `http://192.168.1.20:8000`.

The token is a single shared password, and traffic is plain HTTP. That is fine on a trusted home network but not for exposing the app to the internet; put it behind an HTTPS reverse proxy if you need that.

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
- **SQL tab** — write and run your own SQL SELECT queries directly against the database. Results appear immediately. The app is strictly read-only: the database is opened in read-only mode and only SELECT queries are allowed, so INSERT, UPDATE, DELETE, DDL, `ATTACH` and `PRAGMA` are all rejected by SQLite itself. Queries are limited to 1,000 result rows and 5 seconds by default (`SQL_MAX_ROWS` and `SQL_TIMEOUT_SECONDS` in `.env`).

---

## Swapping to a different database

RAG Database Tool is designed to work with any SQLite database. To use your own data, either:

- **Point the app at your file:** set `DB_PATH=/path/to/your.db` in `.env` (see [Configure](#5-configure-optional)), or
- **Replace the sample:** edit `data/seed.py` to create your own tables (the existing seed is a template), then run `python data/seed.py` to regenerate `data/sample.db`.

Then click "↺ Rebuild" in the sidebar to regenerate the vector index for the new schema.

No code changes are needed. The app reads the schema at runtime, and even the example questions on the welcome screen and the placeholder in the SQL box are generated from your tables.

A few tips for good results on your own data:

- **Declare foreign keys.** The relationships between tables are sent to the model as part of the schema, which is how it knows how to join them. Tables that link by naming convention only (a `user_id` column with no `FOREIGN KEY`) work, but the model has to guess.
- **Long text columns** (articles, descriptions) are embedded by a small model that only reads roughly the first 200 words, so very long text is partly invisible to semantic search. Exact lookups still work through SQL.
- **Very large tables** are indexed up to `RAG_MAX_ROWS_PER_TABLE` rows (the build log warns if it truncates). SQL questions always run against the whole table.
- Only tables are indexed; views are not.
- **Give each database its own index folder.** The index is stored in `CHROMA_PATH` (default `chroma_store`). If you switch between databases, set a different `CHROMA_PATH` for each; otherwise building the index for one replaces the other's, and you would get answers from the wrong data.
- Settings are read at startup, so restart the server after changing `DB_PATH` or `CHROMA_PATH`.

### A second, deliberately awkward test database

`python data/seed_hr.py` creates `data/hr_test.db`, a small HR-style database built to be hard: cryptic column names, a foreign key that names the table but not the column, a table that references itself, and composite keys. It is useful for checking that the app really works on a schema it was not written for (the eval set uses it too). To run the app on it:

```
DB_PATH=data/hr_test.db CHROMA_PATH=chroma_store_hr python -m backend.main
```

On Windows, set the two variables first (`set DB_PATH=data\hr_test.db` and `set CHROMA_PATH=chroma_store_hr` in cmd, or `$env:DB_PATH="data\hr_test.db"` in PowerShell), then run `python -m backend.main`. Click Build Index the first time.

---

## Using it from an MCP client (optional)

Besides the web app, the same database can be offered to any [MCP](https://modelcontextprotocol.io) client (Claude Desktop, Claude Code, ...) through [backend/mcp_server.py](backend/mcp_server.py). This is a separate, optional entry point: the web app does not use it and works without it.

The difference between the two: the web app calls an LLM itself (Text-to-SQL, then the answer). The MCP server never calls an LLM and needs no API key. The *client's* model reads the schema, writes the SQL and composes the answer, and this server only supplies safe access to the data.

| Tool | What it does |
|---|---|
| `get_schema` | tables with row counts, columns, keys, foreign keys and example values |
| `run_select` | runs one read-only `SELECT` / `WITH ... SELECT` (time-limited, rows capped, `truncated` flag) |
| `semantic_search` | finds rows and table summaries by meaning, using the vector index |

```
pip install -r requirements-mcp.txt                # adds the MCP SDK on top of the app's requirements
python -m backend.mcp_server --build-index         # once, for semantic_search (or use Build Index in the web app)
```

Register it with a client, using absolute paths. Claude Code:

```
claude mcp add rag-database -- /full/path/to/.venv/bin/python /full/path/to/backend/mcp_server.py
```

If your client's syntax differs, the command to register is the same two parts: your virtual environment's Python and the path to `backend/mcp_server.py`.

Claude Desktop (`claude_desktop_config.json`; on Windows use `.venv\Scripts\python.exe`):

```json
{
  "mcpServers": {
    "rag-database": {
      "command": "/full/path/to/.venv/bin/python",
      "args": ["/full/path/to/backend/mcp_server.py"]
    }
  }
}
```

It reads the same settings as the web app (`.env`, `DB_PATH`, `CHROMA_PATH`, `SQL_*` limits); relative paths are taken relative to the project folder, not to wherever the client starts it. To point a client at the HR database, add `DB_PATH=data/hr_test.db` and `CHROMA_PATH=chroma_store_hr` to the client's `env` setting for the server.

Safety notes:
- Every query goes through the same read-only guard as the web app's SQL tab, so a client cannot modify the database through it.
- It uses stdio only: the client starts the process on your machine and talks to it over pipes. There is no network port, so `API_TOKEN` does not apply and nothing is exposed.
- stdout carries the protocol, so the server sends everything else that prints (its own log lines, library progress bars) to stderr.
- `semantic_search` loads the embedding model on first use, so the first call is slow.

Versions and testing: the SDK is pinned to `mcp==1.12.4`, the newest release that installs alongside this project's pins (mcp 2.x needs `pydantic>=2.12`, which the app does not use). It is tested in CI through the SDK's own client, both in memory and against a real subprocess over stdio, launched from an unrelated working directory.

It has also been tried by hand in a real client: Claude Code 2.1.336 (the VS Code extension, on Linux) against the sample film database. Registering it with the `claude mcp add` command above worked and the server showed as connected. All three tools worked from a chat: `get_schema` returned the schema, `run_select` answered questions that needed joins, and `semantic_search` returned the nearest rows with their distances (the client's own answer noted when those matches were weak). A `DELETE` sent to `run_select` came back as a tool error saying the interface is read-only, and the data was unchanged. Claude Desktop and Windows/macOS clients have not been tried.

---

## Running the tests

```
pip install -r requirements-dev.txt   # includes the optional MCP SDK so its tests run too
pytest
```

The tests use throwaway databases and a fake embedding model, so they run in a few seconds and need no network, no Ollama and no API key. The same suite runs on every push to `main` and every pull request via GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

---

## Evaluating answer quality

The unit tests prove the code works; the **eval set** measures how well a *model* answers real questions on the two sample databases (the film festival data and the deliberately awkward HR data). It lives in [evals/](evals/) and calls a real LLM, so it is run by hand, not in CI.

```
python data/seed.py && python data/seed_hr.py        # once, if you haven't already
python -m evals.run_evals --provider openrouter --model <model-id>
python -m evals.run_evals --database hr               # only the HR questions
python -m evals.run_evals --only film-2-multiple-winners
python -m evals.run_evals --check                     # no LLM: validate the cases
```

It uses the same settings as the app (your `.env`), builds the search index for each database the first time, and writes a JSON report to `evals/results/` (ignored by git). Each of the 10 questions in [evals/cases.json](evals/cases.json) has a reference SQL query, and 2 of them ask for data that does not exist, where the only right answer is "I don't have that information". For every question it reports:

| Check | Passes when |
|---|---|
| `sql_match` | the SQL the model wrote returns the same data as the reference query (row and column order are ignored, extra columns are allowed) |
| `facts` | the written answer states every value from the reference result |
| `grounded` | every number and capitalised name in the answer appears in what the model was shown (the SQL result, table rows pulled in by keyword grounding, retrieved rows, the schema, the question) |
| refusal | for the "not in the database" questions, the model says so instead of inventing an answer |

A question passes only if all of its checks pass. The report also prints tokens, cost and time per question and in total.

**Tokens and cost** are exactly what the provider reports, summed over every LLM call a question makes (SQL attempts plus the answer). Nothing is estimated and there is no price table: OpenRouter reports a cost, a local Ollama model does not, and that shows as `n/a` rather than `0`. The same numbers are logged to the server console as `[Usage] ...` and sent to the browser as a `usage` event at the end of each chat response.

**Example results.** Each model was run twice through OpenRouter on 5 December 2026, on all 10 questions:

| Model | Passed (run 1 / run 2) | SQL matched the reference (of 8) | Tokens per run | Cost per run | What it missed |
|---|---|---|---|---|---|
| `anthropic/claude-sonnet-5.5` | 10/10, 10/10 | 8, 8 | ~41,300 | ~$0.097 | nothing |
| `meta-llama/llama-3.3-70b-instruct` | 9/10, 9/10 | 7, 7 | ~24,700 | $0.011 to $0.014 | `film-3`: its SQL listed every award winner and never filtered for "more than one festival" |
| `meta-llama/llama-3.1-8b-instruct` | 6/10, 6/10 | 4, 4 | 28,000 to 29,500 | $0.0012 to $0.0014 | `film-2`, `film-3`, `hr-3`, `hr-4`: wrong joins (`film-2`, `film-3`), SQL that failed twice with "no such column" (`hr-3`), and an inner join that dropped employees with no boss (`hr-4`) |

Both "not in the database" questions were answered correctly by all three models. The 8B model first invented a `box_office_revenue` column, got the "no such column" error, and recovered on the retry. Token counts differ between model families because each uses its own tokenizer, so they are not a like-for-like measure of how much text was sent.

The first runs of this table exposed two bugs in the `grounded` check itself, both now fixed and covered by tests: it flagged the citations the prompt asks for ("from Source 2") as invented names and numbers, and it treated a possessive ("Engineering's") as a different word from the name in the data. The strictness about numbers the model works out itself stays on purpose (see below): in one earlier Sonnet run a correct answer failed `grounded` because it added a sum that was not in the SQL result. The table above comes from the fixed checker, and its reports are the only ones counted.

Things to know when reading the results:

- `grounded` is a heuristic, not an LLM judge. It catches invented numbers and invented capitalised names. It does not catch an invented lowercase word, a number written as a word ("three"), or a claim that merely sounds plausible. A number the model computes itself (a sum, a percentage) is flagged, on purpose, because it was not in the data.
- The 8 answerable questions are the ones the prompts were tuned against, so a high score on them overstates how well the tool generalises. Add questions the code has never been tuned on before drawing conclusions.
- Ten questions is a smoke test, not a benchmark, and answers are not fully deterministic. Run it more than once before comparing two models.

---

## Troubleshooting

**"Cannot connect to Ollama"**

- Run `ollama serve` in a separate terminal window and refresh the page. If Ollama is already running, check that it's on the default port 11434 — or set `OLLAMA_BASE_URL` in your `.env` file (see [Configure](#5-configure-optional)).

**The index build says "Database not found"**

- `data/sample.db` doesn't exist yet. Run `python data/seed.py`, then build the index again. If you use your own database, set `DB_PATH` in `.env`.

**A table is only partly indexed**

- Tables larger than `RAG_MAX_ROWS_PER_TABLE` (10,000 rows by default) are truncated, and the build log says so. Raise the limit in `.env` if you need more. A rebuild never discards your existing index until the new one has finished successfully.

**Complex questions (joins, counts) get "I don't have that information"**

- Look under the answer. A "SQL used" note means a query ran, so open it and compare with what you expected. A "Text-to-SQL produced no result" note tells you why it didn't, for example:
  - *the reply was cut off at the token limit* / *the model returned no text*: a "thinking" model used its token budget on reasoning before finishing the SQL. The app retries once with double the budget. If it keeps happening, raise `TEXT_TO_SQL_MAX_TOKENS`, set `TEXT_TO_SQL_REASONING_EFFORT=low` (OpenRouter only), or pick a non-reasoning model.
  - *HTTP 429*: the provider is rate-limiting you (common on free OpenRouter models).
  - *the query failed*: the model wrote bad SQL twice. A larger model usually fixes this.
- Small models (7-8B) often struggle with joins. 70B+ models or hosted models do much better.

**The AI says "I don't have that information" when the data exists**

- Click "↺ Rebuild" in the sidebar to refresh the vector index. This can happen if the database was updated after the index was last built.

**The server won't start and says "Extra inputs are not permitted"**

- A name in your `.env` is not a setting the app knows: usually a typo, or a setting that no longer exists (for example `RAG_CHUNK_SIZE`, which was never used and has been removed). The message names the offending key. Delete or correct that line; `.env.example` lists every valid setting.

**The app loads but the sidebar shows errors**

- Make sure you activated the virtual environment before starting the app.

---

## Included sample dataset

The default database is a hand-curated film festival awards dataset, chosen because it has rich relationships across multiple tables that make for interesting natural language queries.

| Table | Rows | Contents |
|---|---|---|
| films | 30 | International art-house cinema, 1950–2021 |
| directors | 20 | Auteurs from 18 countries |
| festivals | 10 | Cannes, Venice, Berlin, Toronto, Sundance, and more |
| awards | 32 | Festival nominations and wins |
| actors | 20 | International cast members |
| film_cast | 21 | Film and actor relationships with roles |

Some things worth trying:

- Which films won the Palme d'Or at Cannes?
- What is the longest film in the database?
- Show me all films from France
- Which directors have won more than one award, and how many wins does each have?
- Which directors have won awards at more than one festival?
- List all films that featured actors from Japan
- What films were nominated but did not win at Venice?
