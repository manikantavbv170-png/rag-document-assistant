(() => {
  const $ = (id) => document.getElementById(id);
  const messages = $("messages");
  const composer = $("composer");
  const input = $("question");
  const sendBtn = $("send");
  const providerSel = $("provider");
  const providerHint = $("provider-hint");
  const docList = $("doc-list");
  const uploadStatus = $("upload-status");
  const fileInput = $("file-input");
  const uploadZone = $("upload-zone");
  const sidebar = $("sidebar");
  const scrim = $("scrim");

  // Build a message in the DOM with textContent only, so document text is never run as HTML.
  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function ensureInner() {
    let inner = messages.querySelector(".messages-inner");
    if (!inner) {
      messages.textContent = "";
      inner = el("div", "messages-inner");
      messages.appendChild(inner);
    }
    return inner;
  }

  function scrollToEnd() {
    messages.scrollTop = messages.scrollHeight;
  }

  function addUserMessage(text) {
    const row = el("div", "msg user");
    row.appendChild(el("div", "bubble", text));
    ensureInner().appendChild(row);
    scrollToEnd();
  }

  function addPending() {
    const row = el("div", "msg bot");
    row.appendChild(el("div", "avatar", "◎"));
    const bubble = el("div", "bubble");
    const typing = el("div", "typing");
    typing.append(el("span"), el("span"), el("span"));
    bubble.appendChild(typing);
    row.appendChild(bubble);
    ensureInner().appendChild(row);
    scrollToEnd();
    return row;
  }

  function renderAnswer(row, data) {
    const bubble = row.querySelector(".bubble");
    bubble.textContent = "";
    bubble.style.whiteSpace = "pre-wrap";
    bubble.appendChild(el("div", null, data.answer));

    const meta = el("div", "answer-meta");
    if (data.grounded) {
      meta.appendChild(el("span", "pill", "Sources: " + data.citations.join(", ")));
    } else {
      meta.appendChild(el("span", "pill warn", "Not found in documents"));
    }
    meta.appendChild(el("span", "pill", providerLabel(data)));
    if (data.latency_ms !== undefined) meta.appendChild(el("span", "pill", data.latency_ms + " ms"));
    bubble.appendChild(meta);

    if (data.warning) {
      bubble.appendChild(el("div", "hint warn", "LLM unavailable, showing passages instead: " + data.warning));
    }

    if (data.passages && data.passages.length) {
      const details = el("details", "passages");
      details.appendChild(el("summary", null, "Show " + data.passages.length + " cited passage(s)"));
      data.passages.forEach((p) => {
        const block = el("div", "passage");
        block.appendChild(el("span", "src", "[" + p.id + "] " + p.source + " · relevance " + p.score));
        block.appendChild(document.createTextNode(p.text));
        details.appendChild(block);
      });
      bubble.appendChild(details);
    }
    scrollToEnd();
  }

  function renderError(row, message) {
    const bubble = row.querySelector(".bubble");
    bubble.textContent = "";
    bubble.appendChild(el("div", "status error", message));
  }

  function providerLabel(data) {
    if (data.provider === "extractive") return "Passages only";
    return (data.provider === "ollama" ? "Ollama" : "OpenAI") + (data.model ? " · " + data.model : "");
  }

  async function ask(question) {
    addUserMessage(question);
    const row = addPending();
    sendBtn.disabled = true;
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, provider: providerSel.value, k: 4 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed.");
      renderAnswer(row, data);
    } catch (err) {
      renderError(row, err.message || "Something went wrong. Please try again.");
    } finally {
      sendBtn.disabled = false;
      scrollToEnd();
    }
  }

  composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = input.value.trim();
    if (!question || sendBtn.disabled) return;
    input.value = "";
    autoSize();
    $("empty-state")?.remove();
    ask(question);
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      composer.requestSubmit();
    }
  });

  function autoSize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }
  input.addEventListener("input", autoSize);

  document.querySelectorAll(".suggestions button").forEach((btn) => {
    btn.addEventListener("click", () => {
      input.value = btn.dataset.q;
      composer.requestSubmit();
    });
  });

  let providerInfo = {};

  function updateHint() {
    const current = providerInfo[providerSel.value];
    if (providerSel.value === "extractive") {
      providerHint.classList.remove("warn");
      providerHint.textContent = "Showing matching passages from your documents (no AI model).";
    } else if (current && current.available) {
      providerHint.classList.remove("warn");
      providerHint.textContent = "Answers are generated from your documents, with citations.";
    } else {
      providerHint.classList.add("warn");
      providerHint.textContent = (current && current.note) || "This model is not available. Passages will be shown instead.";
    }
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      providerInfo = data.providers;
      providerSel.textContent = "";
      Object.entries(data.providers).forEach(([key, info]) => {
        const opt = el("option", null, info.label + (info.available ? "" : " (unavailable)"));
        opt.value = key;
        opt.disabled = !info.available && key !== "extractive";
        providerSel.appendChild(opt);
      });
      const preferred = providerInfo[data.default_provider];
      providerSel.value = preferred && preferred.available ? data.default_provider : "extractive";
      updateHint();
      if (data.mode && data.mode.public_demo) applyDemoMode();
    } catch {
      providerHint.textContent = "Could not reach the server.";
    }
  }

  providerSel.addEventListener("change", updateHint);

  // Read-only public demo: hide upload, explain the limits, and keep the extractive provider.
  function applyDemoMode() {
    $("demo-banner").hidden = false;
    uploadZone.hidden = true;
    $("chat-subtitle").textContent = "Read-only demo: answers come only from the built-in sample documents.";
    $("empty-state").querySelector("p").textContent =
      "Ask about the built-in sample documents. Uploads are disabled in this public demo.";
  }

  async function loadDocuments() {
    const res = await fetch("/api/documents");
    const data = await res.json();
    $("doc-count").textContent = data.documents.length;
    docList.textContent = "";
    data.documents.forEach((doc) => {
      const li = el("li");
      li.appendChild(el("span", "name", doc.name));
      li.appendChild(el("span", "meta", doc.chunks + " chunks"));
      if (!doc.builtin) {
        const btn = el("button", "remove", "✕");
        btn.type = "button";
        btn.title = "Remove " + doc.name;
        btn.setAttribute("aria-label", "Remove " + doc.name);
        btn.addEventListener("click", () => removeDocument(doc.name));
        li.appendChild(btn);
      }
      docList.appendChild(li);
    });
  }

  async function removeDocument(name) {
    const res = await fetch("/api/documents/" + encodeURIComponent(name), { method: "DELETE" });
    if (res.ok) {
      uploadStatus.className = "status ok";
      uploadStatus.textContent = "Removed " + name;
      loadDocuments();
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    uploadStatus.className = "status";
    uploadStatus.textContent = "Indexing " + file.name + "…";
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch("/api/documents", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed.");
      uploadStatus.className = "status ok";
      uploadStatus.textContent = "Added " + data.name + " (" + data.chunks + " chunks)";
      loadDocuments();
    } catch (err) {
      uploadStatus.className = "status error";
      uploadStatus.textContent = err.message;
    } finally {
      fileInput.value = "";
    }
  }

  fileInput.addEventListener("change", () => uploadFile(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((evt) =>
    uploadZone.addEventListener(evt, (e) => { e.preventDefault(); uploadZone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((evt) =>
    uploadZone.addEventListener(evt, (e) => { e.preventDefault(); uploadZone.classList.remove("drag"); }));
  uploadZone.addEventListener("drop", (e) => uploadFile(e.dataTransfer.files[0]));

  function setSidebar(open) {
    sidebar.classList.toggle("open", open);
    scrim.classList.toggle("show", open);
  }
  $("open-sidebar").addEventListener("click", () => setSidebar(true));
  $("close-sidebar").addEventListener("click", () => setSidebar(false));
  scrim.addEventListener("click", () => setSidebar(false));

  loadHealth();
  loadDocuments();
})();
