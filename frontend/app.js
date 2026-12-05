/* ═══════════════════════════════════════════════════════════════
   RAG Database Tool — app.js
   Handles: provider config, index building, chat (SSE streaming),
            DB browser (table preview + SQL runner)
═══════════════════════════════════════════════════════════════ */

const API = ""; // same origin — FastAPI serves this file

// State
const state = {
  provider: "ollama",
  ollamaModel: "",
  openrouterKey: "",
  openrouterModel: "",
  indexed: false,
  streaming: false,
  history: [], // [{role, content}, ...]
  dbPanelOpen: false,
  activeTable: null,
  activeDBTab: "browse",
  examples: [], // suggested questions, generated from the live schema by the server
};

// Boot
window.addEventListener("DOMContentLoaded", async () => {
  await initAuth();
  loadStatus();
  loadExamples();
  refreshOllama();
});

// ACCESS TOKEN (only used when the server has API_TOKEN set)
const TOKEN_KEY = "rag_api_token";

function getToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

function showAuthPrompt(message) {
  document.getElementById("panel-auth").classList.remove("hidden");
  setStatus(document.getElementById("auth-status"), "err", message);
}

async function initAuth() {
  document.getElementById("auth-token")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") saveToken();
  });
  try {
    const resp = await fetch(`${API}/api/auth`);
    const { required } = await resp.json();
    if (required && !getToken()) showAuthPrompt("token required");
  } catch {
    /* server unreachable — the normal status calls will report it */
  }
}

async function saveToken() {
  const input = document.getElementById("auth-token");
  const token = input.value.trim();
  const statusEl = document.getElementById("auth-status");
  if (!token) {
    setStatus(statusEl, "err", "enter the token");
    return;
  }
  setStatus(statusEl, "loading", "checking…");
  try {
    const resp = await fetch(`${API}/api/status`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (resp.status === 401) {
      setStatus(statusEl, "err", "incorrect token");
      return;
    }
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  } catch (e) {
    setStatus(statusEl, "err", "could not verify token");
    return;
  }
  localStorage.setItem(TOKEN_KEY, token);
  input.value = "";
  setStatus(statusEl, "ok", "token saved");
  loadStatus();
  loadExamples();
  refreshOllama();
}

// STATUS
async function loadStatus() {
  try {
    const data = await api("/api/status");
    updateIndexBadge(data.index);
    renderDBStats(data.db_tables);
    state.indexed = data.index?.indexed ?? false;
  } catch (e) {
    console.warn("Status fetch failed:", e);
  }
}

function updateIndexBadge(index) {
  const badge = document.getElementById("index-badge");
  const meta = document.getElementById("index-status-line");
  if (!index) return;

  if (index.indexed) {
    badge.className = "badge badge--ok";
    badge.textContent = "indexed";
    meta.textContent = `${index.count} documents`;
    state.indexed = true;
  } else {
    badge.className = "badge badge--warn";
    badge.textContent = "not indexed";
    meta.textContent = "Index not built yet";
    state.indexed = false;
  }
}

function renderDBStats(tables) {
  if (!tables) return;
  const grid = document.getElementById("db-stats");
  grid.innerHTML = Object.entries(tables)
    .map(
      ([t, n]) =>
        `<span class="stat-label">${escapeHTML(t)}</span><span class="stat-value">${escapeHTML(n)}</span>`,
    )
    .join("");
}

// PROVIDER
function setProvider(p) {
  state.provider = p;
  document
    .getElementById("btn-ollama")
    .classList.toggle("active", p === "ollama");
  document
    .getElementById("btn-openrouter")
    .classList.toggle("active", p === "openrouter");
  document
    .getElementById("panel-ollama")
    .classList.toggle("hidden", p !== "ollama");
  document
    .getElementById("panel-openrouter")
    .classList.toggle("hidden", p !== "openrouter");
  updateModelIndicator();
}

// Ollama
async function refreshOllama() {
  const statusEl = document.getElementById("ollama-status");
  setStatus(statusEl, "loading", "checking…");
  try {
    const data = await api("/api/ollama/status");
    if (data.connected) {
      setStatus(
        statusEl,
        "ok",
        `connected · ${data.models?.length ?? 0} models`,
      );
      populateSelect(
        "ollama-model",
        data.models.map((m) => ({ value: m.id, label: m.name })),
      );
      const sel = document.getElementById("ollama-model");
      if (sel.options.length > 1) {
        sel.selectedIndex = 1;
        state.ollamaModel = sel.value;
      }
    } else {
      setStatus(statusEl, "err", data.error ?? "not running");
    }
  } catch (e) {
    setStatus(statusEl, "err", "unreachable");
  }
  updateModelIndicator();
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("ollama-model")?.addEventListener("change", (e) => {
    state.ollamaModel = e.target.value;
    updateModelIndicator();
  });
});

// OpenRouter
async function connectOpenRouter() {
  const key = document.getElementById("openrouter-key").value.trim();
  const statusEl = document.getElementById("openrouter-status");
  if (!key) {
    setStatus(statusEl, "err", "enter an API key");
    return;
  }

  state.openrouterKey = key;
  setStatus(statusEl, "loading", "connecting…");
  try {
    const data = await api("/api/models", "POST", {
      provider: "openrouter",
      openrouter_key: key,
    });
    if (data.connected) {
      setStatus(statusEl, "ok", `${data.models?.length ?? 0} models available`);
      const modelSel = document.getElementById("openrouter-model");
      modelSel.classList.remove("hidden");
      populateSelect(
        "openrouter-model",
        data.models.map((m) => ({
          value: m.id,
          label: m.free ? `★ ${m.name}` : m.name,
        })),
      );
      if (modelSel.options.length > 1) {
        modelSel.selectedIndex = 1;
        state.openrouterModel = modelSel.value;
      }
    } else {
      setStatus(statusEl, "err", data.error ?? "connection failed");
    }
  } catch (e) {
    setStatus(statusEl, "err", "request failed");
  }
  updateModelIndicator();
}

document.addEventListener("DOMContentLoaded", () => {
  document
    .getElementById("openrouter-model")
    ?.addEventListener("change", (e) => {
      state.openrouterModel = e.target.value;
      updateModelIndicator();
    });
});

function updateModelIndicator() {
  const el = document.getElementById("model-indicator");
  const model =
    state.provider === "ollama" ? state.ollamaModel : state.openrouterModel;
  el.textContent = model ? `${state.provider} · ${model}` : "no model selected";
}

// RAG INDEX
async function buildIndex(force = false) {
  const btn = document.getElementById("btn-build-index");
  const rebtn = document.getElementById("btn-rebuild-index");
  const progress = document.getElementById("index-progress");

  btn.disabled = true;
  rebtn.disabled = true;
  progress.classList.remove("hidden");
  progress.textContent = "";

  try {
    const resp = await apiFetch("/api/index/build", {
      method: "POST",
      body: JSON.stringify({ force }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        try {
          const ev = JSON.parse(line.slice(5).trim());
          if (ev.type === "progress") {
            progress.textContent += ev.message + "\n";
            progress.scrollTop = progress.scrollHeight;
          } else if (ev.type === "already_indexed") {
            progress.textContent =
              "Index already exists. Use Rebuild to refresh.";
            updateIndexBadge(ev.stats);
          } else if (ev.type === "error") {
            progress.textContent += `\nError: ${ev.message}`;
          } else if (ev.type === "done") {
            if (ev.summary) {
              progress.textContent += `\nDone — ${ev.summary.documents_indexed} documents indexed.`;
            }
            await loadStatus();
          }
        } catch {
          /* skip malformed lines */
        }
      }
    }
  } catch (e) {
    progress.textContent = `Error: ${e.message}`;
  }

  btn.disabled = false;
  rebtn.disabled = false;
}

// CHAT
function handleKey(e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuery();
  }
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 200) + "px";
}

function useExample(btn) {
  const input = document.getElementById("query-input");
  input.value = btn.textContent;
  autoResize(input);
  input.focus();
}

async function sendQuery() {
  const input = document.getElementById("query-input");
  const query = input.value.trim();
  if (!query || state.streaming) return;

  if (!state.indexed) {
    showToast("Build the index first (sidebar → Build Index)", "warn");
    return;
  }

  const model =
    state.provider === "ollama" ? state.ollamaModel : state.openrouterModel;
  if (!model) {
    showToast("Select a model in the sidebar first", "warn");
    return;
  }

  // Clear welcome screen on first message
  const welcome = document.getElementById("welcome");
  if (welcome) welcome.remove();

  input.value = "";
  autoResize(input);
  state.streaming = true;
  document.getElementById("send-btn").disabled = true;

  // Append user message
  appendUserMessage(query);
  state.history.push({ role: "user", content: query });

  // Create assistant message placeholder
  const { msgEl, textEl, sourcesEl, statusEl } = appendAssistantMessage();

  // Stream
  try {
    const body = {
      query,
      history: state.history.slice(0, -1),
      provider: state.provider,
      model,
      openrouter_key:
        state.provider === "openrouter" ? state.openrouterKey : null,
    };

    const resp = await apiFetch("/api/chat", {
      method: "POST",
      body: JSON.stringify(body),
    });

    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let fullText = "";

    // Add blinking cursor
    const cursor = document.createElement("span");
    cursor.className = "cursor-blink";
    textEl.appendChild(cursor);

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        try {
          const ev = JSON.parse(line.slice(5).trim());

          if (ev.type === "status") {
            statusEl.textContent = ev.message;
            statusEl.classList.remove("hidden");
          } else if (ev.type === "sql") {
            renderSqlInfo(sourcesEl, ev);
          } else if (ev.type === "context") {
            statusEl.classList.add("hidden");
            renderSources(sourcesEl, ev.chunks);
          } else if (ev.type === "token") {
            statusEl.classList.add("hidden");
            fullText += ev.text;
            textEl.textContent = fullText;
            textEl.appendChild(cursor);
            scrollToBottom();
          } else if (ev.type === "error") {
            statusEl.classList.add("hidden");
            textEl.textContent = "";
            const errEl = document.createElement("div");
            errEl.className = "message-error";
            errEl.textContent = ev.message;
            msgEl.appendChild(errEl);
            cursor.remove();
          } else if (ev.type === "done") {
            statusEl.classList.add("hidden");
            cursor.remove();
            if (fullText)
              state.history.push({ role: "assistant", content: fullText });
          }
        } catch {
          /* skip */
        }
      }
    }
  } catch (e) {
    textEl.textContent = "";
    const errEl = document.createElement("div");
    errEl.className = "message-error";
    errEl.textContent = `Connection error: ${e.message}`;
    msgEl.appendChild(errEl);
  }

  state.streaming = false;
  document.getElementById("send-btn").disabled = false;
  scrollToBottom();
}

function appendUserMessage(text) {
  const container = document.getElementById("messages");
  const msg = document.createElement("div");
  msg.className = "message msg-user";
  msg.innerHTML = `
    <div class="message-role role--user">You</div>
    <div class="message-content">${escapeHTML(text)}</div>
  `;
  container.appendChild(msg);
  scrollToBottom();
}

function appendAssistantMessage() {
  const container = document.getElementById("messages");
  const msg = document.createElement("div");
  msg.className = "message msg-assistant";

  const contentEl = document.createElement("div");
  contentEl.className = "message-content";

  const statusEl = document.createElement("div");
  statusEl.className = "thinking-status";

  const textEl = document.createElement("div");
  textEl.className = "text-body";

  const sourcesEl = document.createElement("div");
  sourcesEl.className = "context-sources hidden";

  contentEl.appendChild(statusEl);
  contentEl.appendChild(textEl);
  contentEl.appendChild(sourcesEl);

  msg.innerHTML = `<div class="message-role">Assistant</div>`;
  msg.appendChild(contentEl);
  container.appendChild(msg);
  scrollToBottom();
  return { msgEl: msg, textEl, sourcesEl, statusEl };
}

// Shows what the Text-to-SQL step did: the query that was run, or why there isn't one.
function renderSqlInfo(container, info) {
  if (info.not_applicable) return; // the model said this isn't a SQL question
  container.classList.remove("hidden");

  const log = (info.attempt_log || []).join("\n");
  const box = document.createElement("div");
  if (info.error && info.rows !== 0) {
    box.className = "sql-note sql-note--fail";
    box.textContent = `Text-to-SQL produced no result. The answer is based on table lookups and retrieved rows only.`;
    if (log) {
      const pre = document.createElement("pre");
      pre.textContent = log;
      box.appendChild(pre);
    }
  } else {
    const details = document.createElement("details");
    details.className = "sql-note";
    const summary = document.createElement("summary");
    const tries = info.attempts > 1 ? `, ${info.attempts} attempts` : "";
    summary.textContent =
      info.rows === 0
        ? `SQL used — returned no rows${tries}`
        : `SQL used — ${info.rows} row${info.rows === 1 ? "" : "s"}${tries}`;
    const pre = document.createElement("pre");
    pre.textContent = info.query;
    details.appendChild(summary);
    details.appendChild(pre);
    if (log) {
      const earlier = document.createElement("pre");
      earlier.textContent = `Earlier attempts:\n${log}`;
      details.appendChild(earlier);
    }
    box.appendChild(details);
  }
  container.appendChild(box);
}

function renderSources(container, chunks) {
  if (!chunks || chunks.length === 0) return;
  container.classList.remove("hidden");

  const label = document.createElement("div");
  label.className = "sources-label";
  label.textContent = "Retrieved sources";
  container.appendChild(label);

  const row = document.createElement("div");
  row.className = "sources-row";

  chunks.forEach((chunk) => {
    const type = chunk.metadata?.type ?? "doc";
    const name = chunk.metadata?.title ?? chunk.metadata?.name ?? chunk.id;
    const dist =
      chunk.distance != null ? `${(1 - chunk.distance).toFixed(2)}` : "";

    const chip = document.createElement("div");
    chip.className = "source-chip";
    chip.title = chunk.text?.slice(0, 200) ?? "";
    chip.innerHTML = `
      <span class="source-type">${escapeHTML(type)}</span>
      <span>${escapeHTML(name)}</span>
      ${dist ? `<span class="source-dist">${dist}</span>` : ""}
    `;
    row.appendChild(chip);
  });

  container.appendChild(row);
}

function clearChat() {
  state.history = [];
  const container = document.getElementById("messages");
  container.innerHTML = "";

  // Restore welcome screen
  const welcome = document.createElement("div");
  welcome.id = "welcome";
  welcome.className = "welcome-screen";
  welcome.innerHTML = welcomeHTML();
  container.appendChild(welcome);
}

// Welcome screen contents. The example questions come from the server, which
// builds them from whatever database is loaded (see backend/examples.py).
function welcomeHTML() {
  const chips = state.examples
    .map(
      (q) =>
        `<button class="example-chip" onclick="useExample(this)">${escapeHTML(q)}</button>`,
    )
    .join("");
  return `
    <div class="welcome-icon">◈</div>
    <h2 class="welcome-title">Ready to query</h2>
    <p class="welcome-body">Build the index on first run, then ask anything about the database.</p>
    ${chips ? `<div class="example-queries"><p class="examples-label">Try asking</p>${chips}</div>` : ""}
  `;
}

async function loadExamples() {
  try {
    const data = await api("/api/examples");
    state.examples = Array.isArray(data.examples) ? data.examples : [];
    if (data.sql_example) {
      document.getElementById("sql-input").placeholder = data.sql_example;
    }
  } catch (e) {
    console.warn("Examples fetch failed:", e);
    return;
  }
  const welcome = document.getElementById("welcome");
  if (welcome) welcome.innerHTML = welcomeHTML();
}

// DB BROWSER
function toggleDBPanel() {
  state.dbPanelOpen = !state.dbPanelOpen;
  const panel = document.getElementById("db-panel");
  const app = document.getElementById("app");
  const label = document.getElementById("db-panel-toggle-label");

  panel.classList.toggle("hidden", !state.dbPanelOpen);
  app.classList.toggle("db-open", state.dbPanelOpen);
  label.textContent = state.dbPanelOpen
    ? "← Close DB Browser"
    : "Open DB Browser →";

  if (
    state.dbPanelOpen &&
    document.getElementById("table-list").children.length === 0
  ) {
    loadSchema();
  }
}

function switchDBTab(tab, btn) {
  state.activeDBTab = tab;
  document
    .querySelectorAll(".db-tab")
    .forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  document
    .getElementById("db-tab-browse")
    .classList.toggle("hidden", tab !== "browse");
  document
    .getElementById("db-tab-sql")
    .classList.toggle("hidden", tab !== "sql");
}

async function loadSchema() {
  try {
    const data = await api("/api/schema");
    const list = document.getElementById("table-list");
    list.innerHTML = "";
    Object.entries(data.row_counts).forEach(([table, count]) => {
      const chip = document.createElement("button");
      chip.className = "table-chip";
      chip.textContent = `${table} (${count})`;
      chip.onclick = () => loadTablePreview(table, chip);
      list.appendChild(chip);
    });
  } catch (e) {
    console.error("Schema load failed:", e);
  }
}

async function loadTablePreview(tableName, chipEl) {
  // Update active chip
  document
    .querySelectorAll(".table-chip")
    .forEach((c) => c.classList.remove("active"));
  chipEl.classList.add("active");
  state.activeTable = tableName;

  const area = document.getElementById("table-preview-area");
  area.innerHTML = '<div class="preview-placeholder">Loading…</div>';

  try {
    const data = await api(`/api/table/${tableName}?limit=100`);
    area.innerHTML = "";

    const meta = document.createElement("div");
    meta.className = "table-meta";
    meta.textContent = `${data.total} total rows · showing ${data.rows.length}`;
    area.appendChild(meta);

    const wrap = document.createElement("div");
    wrap.className = "data-table-wrap";

    const table = document.createElement("table");
    table.className = "data-table";

    const thead = document.createElement("thead");
    thead.innerHTML = `<tr>${data.columns.map((c) => `<th>${escapeHTML(c)}</th>`).join("")}</tr>`;
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    data.rows.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = row
        .map(
          (cell) =>
            `<td title="${escapeHTML(String(cell ?? ""))}">${escapeHTML(String(cell ?? ""))}</td>`,
        )
        .join("");
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    area.appendChild(wrap);
  } catch (e) {
    area.innerHTML = `<div class="sql-error">Error: ${escapeHTML(e.message)}</div>`;
  }
}

async function runSQL() {
  const sql = document.getElementById("sql-input").value.trim();
  const result = document.getElementById("sql-result");
  if (!sql) return;

  result.innerHTML = '<div class="preview-placeholder">Running…</div>';

  try {
    const data = await api("/api/sql", "POST", { sql });

    if (data.error) {
      result.innerHTML = `<div class="sql-error">${escapeHTML(data.error)}</div>`;
      return;
    }

    result.innerHTML = "";

    const meta = document.createElement("div");
    meta.className = "table-meta";
    meta.textContent = `${data.row_count} row${data.row_count !== 1 ? "s" : ""}`;
    result.appendChild(meta);

    const wrap = document.createElement("div");
    wrap.className = "data-table-wrap";
    const table = document.createElement("table");
    table.className = "data-table";

    const thead = document.createElement("thead");
    thead.innerHTML = `<tr>${data.columns.map((c) => `<th>${escapeHTML(c)}</th>`).join("")}</tr>`;
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    data.rows.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = row
        .map(
          (cell) =>
            `<td title="${escapeHTML(String(cell ?? ""))}">${escapeHTML(String(cell ?? ""))}</td>`,
        )
        .join("");
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    result.appendChild(wrap);
  } catch (e) {
    result.innerHTML = `<div class="sql-error">Request failed: ${escapeHTML(e.message)}</div>`;
  }
}

// UTILITIES
// fetch() wrapper for /api/* calls: adds the access token, and on 401 shows the
// token prompt. Returns the raw Response so streaming callers can read the body.
async function apiFetch(path, opts = {}) {
  const headers = { "Content-Type": "application/json", ...opts.headers };
  const token = getToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const resp = await fetch(`${API}${path}`, { ...opts, headers });
  if (resp.status === 401) {
    showAuthPrompt(token ? "incorrect token" : "token required");
    throw new Error("Unauthorized — enter the access token in the sidebar");
  }
  if (resp.status === 403) {
    const detail = await resp.json().catch(() => ({}));
    throw new Error(detail.detail || "Forbidden");
  }
  return resp;
}

async function api(path, method = "GET", body = null) {
  const opts = { method };
  if (body) opts.body = JSON.stringify(body);
  const resp = await apiFetch(path, opts);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

function setStatus(el, state, text) {
  const dot = el.querySelector(".dot");
  const span = el.querySelector(".status-text");
  dot.className = `dot dot--${state}`;
  span.textContent = text;
}

function populateSelect(id, options) {
  const sel = document.getElementById(id);
  sel.innerHTML = '<option value="">— select model —</option>';
  options.forEach(({ value, label }) => {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = label;
    sel.appendChild(opt);
  });
}

function scrollToBottom() {
  const container = document.getElementById("messages");
  container.scrollTop = container.scrollHeight;
}

function escapeHTML(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg, type = "info") {
  const existing = document.getElementById("toast");
  if (existing) existing.remove();

  const toast = document.createElement("div");
  toast.id = "toast";
  toast.style.cssText = `
    position: fixed; bottom: 100px; left: 50%; transform: translateX(-50%);
    background: var(--bg-elevated); border: 1px solid var(--border);
    color: var(--text); font-family: var(--mono); font-size: 12px;
    padding: 10px 18px; border-radius: 20px; z-index: 999;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    animation: fadeUp 0.2s ease;
  `;
  if (type === "warn") toast.style.borderColor = "var(--amber-bright)";
  toast.textContent = msg;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 3500);
}
