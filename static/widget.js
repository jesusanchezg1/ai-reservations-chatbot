// Chat widget for the AI reservations assistant. Plain JavaScript, no build step.
// It posts each message to /api/chat and reads the Server-Sent Events stream.
(function () {
  "use strict";

  const API = "/api/chat";
  const MAX_CHARS = 800;
  const STATE_KEY = "caw_state_v1";

  const GREETING =
    "Hi! I'm the virtual host of Casa Ámbar. I can check availability and book a table, answer menu and allergen questions, or take a catering request.\n" +
    "¿Prefieres español? Escríbeme en español.";
  const CHIPS = [
    "Table for 4 this Friday at 7?",
    "What are your vegan options?",
    "Mesa para 2 mañana",
    "Catering for 30 people",
  ];
  const NETWORK_ERROR = "Connection problem. Please try again.";

  // ---------- state (kept per browser tab, so a reload keeps the chat) ----------
  function newId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return "s" + Date.now().toString(36) + Math.random().toString(36).slice(2, 12);
  }
  function loadState() {
    try {
      const s = JSON.parse(sessionStorage.getItem(STATE_KEY));
      if (s && typeof s.id === "string" && Array.isArray(s.msgs)) return s;
    } catch (_) { /* ignore */ }
    return { id: newId(), msgs: [] };
  }
  let state = loadState();
  function saveState() {
    try { sessionStorage.setItem(STATE_KEY, JSON.stringify(state)); } catch (_) { /* ignore */ }
  }

  // ---------- rendering ----------
  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  // Light formatting: **bold**, "- " lists, line breaks. Everything is escaped first.
  function format(text) {
    const lines = escapeHtml(text.trim()).split("\n");
    let out = "", inList = false;
    for (const raw of lines) {
      const line = raw.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      const item = line.match(/^\s*[-•*]\s+(.*)$/);
      if (item) {
        if (!inList) { out += "<ul>"; inList = true; }
        out += "<li>" + item[1] + "</li>";
        continue;
      }
      if (inList) { out += "</ul>"; inList = false; }
      out += line.trim() ? line + "<br>" : "<br>";
    }
    if (inList) out += "</ul>";
    return out.replace(/(<br>)+$/, "").replace(/(<br>){3,}/g, "<br><br>");
  }

  const ICON_CHAT = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>';
  const ICON_CLOSE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
  const ICON_SEND = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 2L11 13"/><path d="M22 2l-7 20-4-9-9-4z"/></svg>';

  const root = document.createElement("div");
  root.className = "caw-root";
  root.innerHTML =
    '<div class="caw-panel" role="dialog" aria-label="Chat with Casa Ámbar">' +
      '<div class="caw-header">' +
        '<div class="caw-avatar" aria-hidden="true">CA</div>' +
        '<div class="caw-title"><strong>Casa Ámbar</strong><span>AI host · English / Español</span></div>' +
        '<button class="caw-icon-btn caw-reset" type="button" title="Start a new chat">New chat</button>' +
        '<button class="caw-icon-btn caw-close" type="button" aria-label="Close chat" style="width:32px;height:32px">' + ICON_CLOSE + "</button>" +
      "</div>" +
      '<div class="caw-messages" aria-live="polite"></div>' +
      '<div class="caw-chips"></div>' +
      '<form class="caw-form">' +
        '<textarea class="caw-input" rows="1" maxlength="' + MAX_CHARS + '" placeholder="Type a message…" aria-label="Message"></textarea>' +
        '<button class="caw-send" type="submit" aria-label="Send">' + ICON_SEND + "</button>" +
      "</form>" +
      '<div class="caw-footnote">AI assistant for a fictitious restaurant (demo). It can make mistakes.</div>' +
    "</div>" +
    '<button class="caw-launcher" type="button" aria-label="Open chat">' + ICON_CHAT + "</button>";
  document.body.appendChild(root);

  const $ = (sel) => root.querySelector(sel);
  const messagesEl = $(".caw-messages");
  const chipsEl = $(".caw-chips");
  const form = $(".caw-form");
  const input = $(".caw-input");
  const sendBtn = $(".caw-send");

  let busy = false;
  let controller = null;

  function scrollDown() { messagesEl.scrollTop = messagesEl.scrollHeight; }

  function addBubble(role, text, isError) {
    const el = document.createElement("div");
    el.className = "caw-msg " + (role === "user" ? "caw-user" : "caw-bot") + (isError ? " caw-error" : "");
    if (role === "user") el.textContent = text; else el.innerHTML = format(text);
    messagesEl.appendChild(el);
    scrollDown();
    return el;
  }

  function renderChips() {
    chipsEl.innerHTML = "";
    if (state.msgs.length) return;
    for (const label of CHIPS) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "caw-chip";
      b.textContent = label;
      b.addEventListener("click", () => send(label));
      chipsEl.appendChild(b);
    }
  }

  function renderAll() {
    messagesEl.innerHTML = "";
    addBubble("bot", GREETING);
    for (const m of state.msgs) addBubble(m.role, m.text, m.error);
    renderChips();
  }

  function setBusy(value) {
    busy = value;
    sendBtn.disabled = value;
  }

  // ---------- streaming ----------
  async function* readEvents(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) !== -1) {
        const chunk = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const data = chunk.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
        if (data) {
          try { yield JSON.parse(data); } catch (_) { /* skip a malformed event */ }
        }
      }
    }
  }

  async function send(text) {
    text = (text || "").trim();
    if (!text || busy) return;
    if (text.length > MAX_CHARS) text = text.slice(0, MAX_CHARS);
    setBusy(true);
    input.value = "";
    autoGrow();
    chipsEl.innerHTML = "";

    state.msgs.push({ role: "user", text });
    saveState();
    addBubble("user", text);

    const bubble = addBubble("bot", "");
    bubble.innerHTML = '<span class="caw-typing" aria-label="Typing"><i></i><i></i><i></i></span>';
    const status = document.createElement("div");
    status.className = "caw-status";
    status.hidden = true;
    messagesEl.appendChild(status);

    let reply = "";
    let roundStart = 0;
    let finished = false;

    const show = () => { if (reply.trim()) bubble.innerHTML = format(reply); scrollDown(); };
    const fail = (message) => {
      reply = message;
      bubble.classList.add("caw-error");
      bubble.innerHTML = format(message);
      finished = true;
    };

    controller = new AbortController();
    const sessionAtStart = state.id;
    try {
      const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.id, message: text }),
        signal: controller.signal,
      });
      if (!res.ok) {
        let detail = "";
        try { detail = (await res.json()).detail; } catch (_) { /* ignore */ }
        fail(typeof detail === "string" && detail ? detail : NETWORK_ERROR);
      } else {
        for await (const ev of readEvents(res)) {
          if (ev.type === "round") {
            // A new model turn after a tool call: separate it from earlier text.
            if (reply && !reply.endsWith("\n")) reply += "\n\n";
            roundStart = reply.length;
          } else if (ev.type === "text") {
            status.hidden = true;
            reply += ev.text;
            show();
          } else if (ev.type === "status") {
            status.textContent = ev.text;
            status.hidden = false;
            scrollDown();
          } else if (ev.type === "retry") {
            // The server is asking the model again: drop the text of the failed attempt.
            reply = reply.slice(0, roundStart);
            show();
          } else if (ev.type === "error") {
            fail(ev.text || NETWORK_ERROR);
          } else if (ev.type === "done") {
            finished = true;
          }
        }
        if (!finished) fail(NETWORK_ERROR);
      }
    } catch (err) {
      if (err && err.name === "AbortError") return; // "New chat" was pressed
      fail(NETWORK_ERROR);
    } finally {
      status.remove();
      controller = null;
      if (state.id === sessionAtStart) setBusy(false);
    }

    if (!reply.trim()) fail(NETWORK_ERROR);
    const isError = bubble.classList.contains("caw-error");
    if (state.id === sessionAtStart) {
      state.msgs.push({ role: "bot", text: reply.trim(), error: isError });
      saveState();
    }
  }

  // ---------- events ----------
  function autoGrow() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 110) + "px";
  }
  function open() {
    root.classList.add("caw-open");
    setTimeout(() => input.focus(), 50);
  }
  function close() { root.classList.remove("caw-open"); }

  $(".caw-launcher").addEventListener("click", () => (root.classList.contains("caw-open") ? close() : open()));
  $(".caw-close").addEventListener("click", close);
  $(".caw-reset").addEventListener("click", () => {
    if (controller) controller.abort();
    state = { id: newId(), msgs: [] };
    saveState();
    setBusy(false);
    renderAll();
    input.focus();
  });
  form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(input.value); }
  });
  document.querySelectorAll("[data-open-chat]").forEach((el) => el.addEventListener("click", open));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });

  renderAll();
  if (state.msgs.length) open();
})();
