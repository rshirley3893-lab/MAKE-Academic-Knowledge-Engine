const DEFAULT_PROJECT_ID = 1;

const state = {
  projectId: DEFAULT_PROJECT_ID,
  documents: [],
  selectedDocIds: new Set(),
  sessions: [],
  activeSessionId: null,
  mode: "chat",
  messages: [],
  streaming: false
};

const $ = (id) => document.getElementById(id);

if (window.mermaid) {
  mermaid.initialize({
    startOnLoad: false,
    theme: "neutral",
    securityLevel: "loose",
    flowchart: { htmlLabels: false, curve: "basis" }
  });
}

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 2800);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function safeJson(val, fallback) {
  if (val == null) return fallback;
  if (typeof val === "string") {
    try { return JSON.parse(val); } catch { return fallback; }
  }
  return val;
}

/* ---------- Markdown, KaTeX & Mermaid Rendering ---------- */
function renderMarkdownInto(container, markdownText) {
  let text = markdownText || "";
  const codeStore = [];
  const mathStore = [];

  // 1. Protect fenced and inline code blocks so $ inside code is untouched
  text = text.replace(/```[\s\S]*?```|`[^`\n]+`/g, (match) => {
    const id = codeStore.length;
    codeStore.push(match);
    return `MAKECODE${id}END`;
  });

  // 2. Protect display & inline LaTeX before marked strips backslashes or italicizes _
  const storeMath = (match) => {
    const id = mathStore.length;
    mathStore.push(match);
    return `MAKEMATH${id}END`;
  };
  text = text
    .replace(/\$\$[\s\S]+?\$\$/g, storeMath)
    .replace(/\\\[[\s\S]+?\\\]/g, storeMath)
    .replace(/\\\([\s\S]+?\\\)/g, storeMath)
    .replace(/(?<!\\)\$(?!\s)(?:\\.|[^$\n])+?(?<!\s)\$(?!\d)/g, storeMath);

  // 3. Restore code blocks so marked renders them normally
  text = text.replace(/MAKECODE(\d+)END/g, (_, idx) => codeStore[Number(idx)]);

  const rawHtml = window.marked ? marked.parse(text) : `<p>${escapeHtml(text)}</p>`;
  const cleanHtml = window.DOMPurify ? DOMPurify.sanitize(rawHtml) : rawHtml;

  // 4. Tag [1], [2] citations BEFORE restoring math (prevents breaking [1] inside equations)
  let finalHtml = cleanHtml.replace(
    /\[(\d{1,2})\](?!\()/g,
    '<span class="cite-tag">[$1]</span>'
  );

  // 5. Restore LaTeX (HTML-escaped so < and > parse cleanly in KaTeX)
  finalHtml = finalHtml.replace(
    /MAKEMATH(\d+)END/g,
    (_, idx) => escapeHtml(mathStore[Number(idx)])
  );
  container.innerHTML = finalHtml;

  if (window.renderMathInElement) {
    try {
      renderMathInElement(container, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false }
        ],
        throwOnError: false
      });
    } catch { /* ignore incomplete LaTeX mid-stream */ }
  }
}

function sanitizeMermaidSource(src) {
  return src.replace(/"([^"]*)"/g, (_, inner) => {
    let clean = inner
      // Turn literal \n into Mermaid line breaks
      .replace(/\\n/g, "<br/>")
      // Prevent Mermaid v11 "Unsupported markdown: list" on numbered or bulleted labels
      .replace(/(^|<br\/>)\s*(\d+)\.\s+/g, "$1$2) ")
      .replace(/(^|<br\/>)\s*[-*]\s+/g, "$1• ");
    return `"${clean}"`;
  });
}

async function renderMermaidDiagrams(container) {
  if (!window.mermaid) return;
  const codeBlocks = container.querySelectorAll("pre > code.language-mermaid");
  for (let i = 0; i < codeBlocks.length; i++) {
    const codeEl = codeBlocks[i];
    const preEl = codeEl.parentElement;
    const source = sanitizeMermaidSource(codeEl.textContent.trim());
    if (!source) continue;

    const id = `mmd_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`;
    try {
      const { svg } = await mermaid.render(id, source);
      const frame = document.createElement("div");
      frame.className = "mermaid-frame";
      frame.innerHTML = svg;
      preEl.replaceWith(frame);
    } catch {
      // Leave clean monospace code block if Mermaid syntax has a quirk
      const stale = document.getElementById(`d${id}`);
      if (stale) stale.remove();
    }
  }
}

async function captureDiagramsAsPng(container) {
  const svgs = [...container.querySelectorAll(".mermaid-frame svg")];
  const pngs = [];

  for (const svg of svgs) {
    try {
      const clone = svg.cloneNode(true);
      const rect = svg.getBoundingClientRect();
      const vb = svg.viewBox?.baseVal;
      const w = Math.max(Math.ceil(vb?.width || rect.width || 720), 320);
      const h = Math.max(Math.ceil(vb?.height || rect.height || 360), 180);

      clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
      clone.setAttribute("width", String(w));
      clone.setAttribute("height", String(h));

      // Paint white background behind SVG so PDF/DOCX looks crisp
      const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bg.setAttribute("width", "100%");
      bg.setAttribute("height", "100%");
      bg.setAttribute("fill", "#ffffff");
      clone.insertBefore(bg, clone.firstChild);

      const svgStr = new XMLSerializer().serializeToString(clone);
      const svgUrl = `data:image/svg+xml;base64,${btoa(unescape(encodeURIComponent(svgStr)))}`;

      const dataUrl = await new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
          const scale = 2;
          const canvas = document.createElement("canvas");
          canvas.width = w * scale;
          canvas.height = h * scale;
          const ctx = canvas.getContext("2d");
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.scale(scale, scale);
          ctx.drawImage(img, 0, 0, w, h);
          try {
            resolve(canvas.toDataURL("image/png"));
          } catch {
            resolve(null);
          }
        };
        img.onerror = () => resolve(null);
        img.src = svgUrl;
      });
      pngs.push(dataUrl);
    } catch {
      pngs.push(null);
    }
  }
  return pngs;
}

/* ---------- Sources (Right Sidebar) ---------- */
async function loadDocuments() {
  const res = await fetch(`/api/projects/${state.projectId}/documents`);
  state.documents = await res.json();
  if (!state.selectedDocIds.size) {
    state.selectedDocIds = new Set(state.documents.map((d) => d.id));
  } else {
    const valid = new Set(state.documents.map((d) => d.id));
    for (const id of [...state.selectedDocIds]) {
      if (!valid.has(id)) state.selectedDocIds.delete(id);
    }
  }
  renderDocuments();
}

function renderDocuments() {
  $("topSourceCount").textContent = String(state.documents.length);
  const list = $("sourceList");
  list.innerHTML = "";

  if (!state.documents.length) {
    list.innerHTML = `<div class="muted" style="text-align:center;padding:12px 0">Upload documents to begin.</div>`;
    return;
  }

  for (const doc of state.documents) {
    const row = document.createElement("div");
    row.className = "source-item";
    const checked = state.selectedDocIds.has(doc.id) ? "checked" : "";
    row.innerHTML = `
      <input type="checkbox" ${checked} />
      <div class="source-info">
        <div class="source-name" title="${escapeHtml(doc.title)}">${escapeHtml(doc.title)}</div>
        <div class="source-meta">
          <span class="ext-tag">${escapeHtml(doc.file_type)}</span>
          <span>${doc.parent_count} sections</span>
        </div>
      </div>
      <button class="source-del" title="Remove">&#10005;</button>
    `;

    row.querySelector("input").addEventListener("change", (e) => {
      if (e.target.checked) state.selectedDocIds.add(doc.id);
      else state.selectedDocIds.delete(doc.id);
    });

    row.querySelector(".source-del").addEventListener("click", async () => {
      if (!confirm(`Remove "${doc.title}"?`)) return;
      await fetch(`/api/projects/${state.projectId}/documents/${doc.id}`, { method: "DELETE" });
      state.selectedDocIds.delete(doc.id);
      showToast("Source removed");
      await loadDocuments();
    });

    list.appendChild(row);
  }
}

async function handleUploads(files) {
  for (const file of files) {
    const form = new FormData();
    form.append("file", file);

    const jobEl = document.createElement("div");
    jobEl.className = "job-item";
    jobEl.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(file.name)}</span><strong>Uploading</strong>`;
    $("uploadJobs").prepend(jobEl);

    try {
      const res = await fetch(`/api/projects/${state.projectId}/ingest`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        jobEl.querySelector("strong").textContent = "Error";
        showToast(data.detail || "Upload failed");
        continue;
      }
      pollJob(data.job_id, jobEl);
    } catch {
      jobEl.querySelector("strong").textContent = "Failed";
    }
  }
}

function pollJob(jobId, jobEl) {
  const statusEl = jobEl.querySelector("strong");
  const timer = setInterval(async () => {
    try {
      const res = await fetch(`/api/ingest/jobs/${jobId}`);
      const job = await res.json();
      statusEl.textContent = job.status;
      if (["indexed", "skipped_duplicate", "empty", "failed"].includes(job.status)) {
        clearInterval(timer);
        if (job.status === "indexed") {
          statusEl.textContent = "Ready";
          showToast(`Indexed ${job.filename}`);
          await loadDocuments();
          if (job.result?.document_id) state.selectedDocIds.add(job.result.document_id);
          renderDocuments();
        } else if (job.status === "skipped_duplicate") {
          statusEl.textContent = "Already added";
          showToast(`${job.filename} already indexed`);
        } else {
          statusEl.textContent = "Failed";
          showToast(job.error || "Indexing failed");
        }
        setTimeout(() => jobEl.remove(), 4000);
      }
    } catch {
      clearInterval(timer);
    }
  }, 1500);
}

/* ---------- Chats (Left Sidebar) ---------- */
async function loadSessions() {
  const res = await fetch(`/api/projects/${state.projectId}/sessions`);
  state.sessions = await res.json();
  renderSessions();
}

function renderSessions() {
  const list = $("chatList");
  list.innerHTML = "";
  if (!state.sessions.length) {
    list.innerHTML = `<div class="muted" style="padding:8px 6px">No chats yet.</div>`;
    return;
  }

  for (const s of state.sessions) {
    const item = document.createElement("div");
    item.className = `chat-item ${s.id === state.activeSessionId ? "active" : ""}`;
    item.innerHTML = `
      <span class="chat-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>
      <button class="chat-del" title="Delete chat">&#10005;</button>
    `;
    item.addEventListener("click", (e) => {
      if (e.target.closest(".chat-del")) return;
      openSession(s);
    });
    item.querySelector(".chat-del").addEventListener("click", async () => {
      await fetch(`/api/projects/${state.projectId}/sessions/${s.id}`, { method: "DELETE" });
      if (state.activeSessionId === s.id) startNewChat();
      await loadSessions();
    });
    list.appendChild(item);
  }
}

async function openSession(session) {
  state.activeSessionId = session.id;
  setMode(session.mode || "chat");
  const res = await fetch(`/api/projects/${state.projectId}/sessions/${session.id}/messages`);
  const rows = await res.json();
  state.messages = rows.map((r) => ({
    role: r.role,
    content: r.content,
    citations: safeJson(r.citations, []),
    metadata: safeJson(r.metadata, {})
  }));
  renderSessions();
  await renderThread();
}

function startNewChat() {
  state.activeSessionId = null;
  state.messages = [];
  renderSessions();
  renderThread();
}

/* ---------- Thread Rendering & Export ---------- */
async function renderThread() {
  const hero = $("heroState");
  const thread = $("messageThread");

  if (!state.messages.length) {
    hero.classList.remove("hidden");
    thread.classList.add("hidden");
    thread.innerHTML = "";
    return;
  }

  hero.classList.add("hidden");
  thread.classList.remove("hidden");
  thread.innerHTML = "";

  for (let i = 0; i < state.messages.length; i++) {
    const node = buildMessageNode(state.messages[i], i);
    thread.appendChild(node);
    if (state.messages[i].role === "assistant") {
      await renderMermaidDiagrams(node.querySelector(".msg-body"));
    }
  }
  thread.scrollTop = thread.scrollHeight;
}

function buildMessageNode(msg, idx) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${msg.role}`;

  if (msg.role === "user") {
    wrap.innerHTML = `<div class="msg-user-bubble">${escapeHtml(msg.content)}</div>`;
    return wrap;
  }

  const card = document.createElement("article");
  card.className = "msg-assistant-card";

  const body = document.createElement("div");
  body.className = "msg-body";
  renderMarkdownInto(body, msg.content);
  card.appendChild(body);

  const citations = msg.citations || [];
  const meta = msg.metadata || {};
  const metaLabel = meta.model
    ? `${meta.provider || "llm"} · ${meta.model}${meta.timings_ms?.total ? ` · ${(meta.timings_ms.total / 1000).toFixed(1)}s` : ""}`
    : "";

  const footer = document.createElement("div");
  footer.className = "msg-footer";
  footer.innerHTML = `
    <div class="footer-left">
      <button class="action-btn btn-sources">${citations.length ? `Sources (${citations.length})` : "Sources (0)"}</button>
      <span class="meta-text">${escapeHtml(metaLabel)}</span>
    </div>
    <div class="footer-actions">
      <button class="action-btn" data-act="copy">Copy</button>
      <button class="action-btn" data-act="pdf">Export PDF</button>
      <button class="action-btn" data-act="docx">Export DOCX</button>
    </div>
  `;

  const drawer = document.createElement("div");
  drawer.className = "sources-drawer hidden";
  populateSourcesDrawer(drawer, citations);

  footer.querySelector(".btn-sources").addEventListener("click", () => {
    drawer.classList.toggle("hidden");
  });

  footer.querySelector('[data-act="copy"]').addEventListener("click", async () => {
    await navigator.clipboard.writeText(msg.content);
    showToast("Copied Markdown");
  });

  for (const fmt of ["pdf", "docx"]) {
    footer.querySelector(`[data-act="${fmt}"]`).addEventListener("click", async () => {
      const heading = msg.content.match(/^#\s+(.+)$/m)?.[1] || `Academic_Answer_${idx + 1}`;
      const diagrams = await captureDiagramsAsPng(body);
      await exportOutput(heading.slice(0, 60), msg.content, fmt, msg.citations || [], diagrams);
    });
  }

  card.appendChild(footer);
  card.appendChild(drawer);
  wrap.appendChild(card);
  return wrap;
}

function populateSourcesDrawer(drawer, citations) {
  if (!citations.length) {
    drawer.innerHTML = `<div class="muted">No source citations attached.</div>`;
    return;
  }
  drawer.innerHTML = citations
    .map(
      (c) => `
      <div class="source-ref">
        <strong>[${c.index}] ${escapeHtml(c.doc_title)}</strong> — ${escapeHtml(c.section_title)} (${escapeHtml(c.page_label || "")})
      </div>`
    )
    .join("");
}

async function exportOutput(title, content, format, citations, diagrams) {
  showToast(`Compiling ${format.toUpperCase()}…`);
  try {
    const res = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content, format, citations, diagrams })
    });
    if (!res.ok) throw new Error("Export failed");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${title.replace(/[^a-zA-Z0-9_-]/g, "_")}.${format}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`Downloaded ${format.toUpperCase()}`);
  } catch (err) {
    showToast(err.message);
  }
}

/* ---------- Streaming Query ---------- */
async function sendQuery(overrideText = null, overrideMode = null) {
  if (state.streaming) return;
  if (overrideMode) setMode(overrideMode);

  const input = $("queryInput");
  const query = (overrideText ?? input.value).trim();
  if (!query) return;

  const selectedIds = [...state.selectedDocIds];
  const payload = {
    query,
    mode: state.mode,
    session_id: state.activeSessionId,
    selected_doc_ids: selectedIds.length && selectedIds.length < state.documents.length ? selectedIds : null,
    top_k: state.mode === "document" ? 10 : 6,
    use_reranker: true,
    private_mode: $("optGroq").checked
  };

  input.value = "";
  autoResize();
  state.streaming = true;
  $("btnSend").disabled = true;

  state.messages.push({ role: "user", content: query, metadata: { mode: state.mode } });
  const assistantMsg = { role: "assistant", content: "", citations: [], metadata: { mode: state.mode } };
  state.messages.push(assistantMsg);

  $("heroState").classList.add("hidden");
  const thread = $("messageThread");
  thread.classList.remove("hidden");

  const userNode = buildMessageNode(state.messages[state.messages.length - 2], state.messages.length - 2);
  const asstNode = buildMessageNode(assistantMsg, state.messages.length - 1);
  thread.appendChild(userNode);
  thread.appendChild(asstNode);

  const bodyEl = asstNode.querySelector(".msg-body");
  const metaEl = asstNode.querySelector(".meta-text");
  const srcBtn = asstNode.querySelector(".btn-sources");
  const drawer = asstNode.querySelector(".sources-drawer");
  bodyEl.innerHTML = `<span class="muted">Searching sources &amp; synthesizing…</span>`;
  thread.scrollTop = thread.scrollHeight;

  try {
    const res = await fetch(`/api/projects/${state.projectId}/query/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!res.ok || !res.body) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "message";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const raw of lines) {
        const line = raw.trimEnd();
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const rawData = line.slice(5).trim();
          if (!rawData) continue;
          const parsed = JSON.parse(rawData);

          if (currentEvent === "citations") {
            assistantMsg.citations = parsed;
            srcBtn.textContent = `Sources (${parsed.length})`;
            populateSourcesDrawer(drawer, parsed);
          } else if (currentEvent === "token") {
            assistantMsg.content += parsed;
            renderMarkdownInto(bodyEl, assistantMsg.content);
            thread.scrollTop = thread.scrollHeight;
          } else if (currentEvent === "done") {
            state.activeSessionId = parsed.session_id || state.activeSessionId;
            assistantMsg.metadata = parsed;
            metaEl.textContent = `${parsed.provider} · ${parsed.model}${parsed.timings_ms?.total ? ` · ${(parsed.timings_ms.total / 1000).toFixed(1)}s` : ""}`;
            await renderMermaidDiagrams(bodyEl);
            await loadSessions();
          } else if (currentEvent === "error") {
            throw new Error(parsed.detail || "Synthesis failed");
          }
        }
      }
    }
  } catch (err) {
    assistantMsg.content = `**Error:** ${err.message}`;
    renderMarkdownInto(bodyEl, assistantMsg.content);
    showToast(err.message);
  } finally {
    state.streaming = false;
    $("btnSend").disabled = false;
  }
}

/* ---------- Controls ---------- */
function setMode(mode) {
  const valid = ["chat", "summary", "qa_bank", "document"].includes(mode) ? mode : "chat";
  state.mode = valid;
  document.querySelectorAll(".intent-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === valid);
  });
}

function autoResize() {
  const el = $("queryInput");
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
}

function bindEvents() {
  $("btnToggleLeft").addEventListener("click", () => $("layoutShell").classList.toggle("hide-left"));
  $("btnToggleRight").addEventListener("click", () => $("layoutShell").classList.toggle("hide-right"));
  $("btnNewChat").addEventListener("click", startNewChat);

  document.querySelectorAll(".intent-pill").forEach((pill) => {
    pill.addEventListener("click", () => setMode(pill.dataset.mode));
  });

  document.querySelectorAll(".quick-card").forEach((card) => {
    card.addEventListener("click", () => sendQuery(card.dataset.prompt, card.dataset.mode));
  });

  $("btnSelectAll").addEventListener("click", () => {
    state.selectedDocIds = new Set(state.documents.map((d) => d.id));
    renderDocuments();
  });
  $("btnSelectNone").addEventListener("click", () => {
    state.selectedDocIds.clear();
    renderDocuments();
  });

  const dz = $("dropZone");
  const fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  fi.addEventListener("change", (e) => {
    handleUploads([...e.target.files]);
    fi.value = "";
  });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    handleUploads([...e.dataTransfer.files]);
  });

  $("btnSend").addEventListener("click", () => sendQuery());
  $("queryInput").addEventListener("input", autoResize);
  $("queryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery();
    }
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  await Promise.all([loadDocuments(), loadSessions()]);
});
