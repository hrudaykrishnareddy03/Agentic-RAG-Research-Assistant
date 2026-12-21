(() => {
  const $ = (id) => document.getElementById(id);
  const app = document.querySelector(".app");
  const el = {
    side: $("side"), burger: $("burger"), newChat: $("newChat"), drop: $("drop"), file: $("file"),
    docs: $("docs"), count: $("count"), recent: $("recent"), key: $("key"), scroll: $("scroll"),
    thread: $("thread"), form: $("form"), q: $("q"), attach: $("attach"), model: $("model"),
    send: $("send"), stop: $("stop"),
  };
  let sid = sessionStorage.getItem("rp_sid") || "";
  let maxFiles = 3;
  let controller = null;
  const recent = [];

  el.key.value = sessionStorage.getItem("rp_key") || "";
  el.key.addEventListener("input", () => sessionStorage.setItem("rp_key", el.key.value.trim()));

  const headers = (extra = {}) => ({
    "X-Session-Id": sid,
    "X-Gemini-Key": el.key.value.trim(),
    ...extra,
  });
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  async function ensureSession() {
    if (sid) return;
    const r = await fetch("/api/session", { method: "POST" });
    const j = await r.json();
    sid = j.session_id;
    sessionStorage.setItem("rp_sid", sid);
    if (j.max_files) maxFiles = j.max_files;
    if (j.model) el.model.textContent = j.model;
  }

  /* ---------- library ---------- */
  function renderDocs(list) {
    const names = (Array.isArray(list) ? list : list.files || []).map((f) => (typeof f === "string" ? f : f.name || f.file));
    el.docs.innerHTML = "";
    names.forEach((n) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>📄</span><span class="n" title="${esc(n)}">${esc(n)}</span><button class="x" title="Remove">✕</button>`;
      li.querySelector(".x").onclick = async () => {
        await fetch("/api/library/" + encodeURIComponent(n), { method: "DELETE", headers: headers() });
        loadLibrary();
      };
      el.docs.appendChild(li);
    });
    el.count.textContent = `${names.length}/${maxFiles}`;
  }
  async function loadLibrary() {
    try {
      await ensureSession();
      let r = await fetch("/api/library", { headers: headers() });
      if (r.status === 404 || r.status === 410) { sessionStorage.removeItem("rp_sid"); sid = ""; await ensureSession(); r = await fetch("/api/library", { headers: headers() }); }
      renderDocs(await r.json());
    } catch (e) { /* offline or starting up */ }
  }
  async function upload(files) {
    const pdfs = [...files].filter((f) => /\.pdf$/i.test(f.name));
    if (!pdfs.length) return;
    await ensureSession();
    const fd = new FormData();
    pdfs.forEach((f) => fd.append("files", f));
    const busy = document.createElement("li");
    busy.className = "busy";
    busy.textContent = "Indexing… this can take a minute";
    el.docs.appendChild(busy);
    try {
      const r = await fetch("/api/library", { method: "POST", headers: headers(), body: fd });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        alert(j.detail || "Upload failed");
      }
    } catch { alert("Upload failed"); }
    loadLibrary();
  }
  el.drop.onclick = () => el.file.click();
  el.attach.onclick = () => el.file.click();
  el.file.onchange = () => { upload(el.file.files); el.file.value = ""; };
  ["dragover", "dragenter"].forEach((ev) => el.drop.addEventListener(ev, (e) => { e.preventDefault(); el.drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => el.drop.addEventListener(ev, (e) => { e.preventDefault(); el.drop.classList.remove("over"); }));
  el.drop.addEventListener("drop", (e) => upload(e.dataTransfer.files));

  /* ---------- chat ---------- */
  function renderRecent() {
    el.recent.innerHTML = "";
    recent.slice().reverse().forEach((t) => {
      const li = document.createElement("li");
      li.textContent = t.q;
      li.onclick = () => t.node.scrollIntoView({ behavior: "smooth" });
      el.recent.appendChild(li);
    });
  }
  function linkCites(html) {
    return html.replace(/\[(\d{1,2})\]/g, '<span class="cite">$1</span>');
  }
  function renderAnswer(node, md) {
    const html = DOMPurify.sanitize(marked.parse(md || ""));
    node.innerHTML = linkCites(html);
    node.querySelectorAll("a").forEach((a) => { a.target = "_blank"; a.rel = "noopener noreferrer"; });
  }
  function renderSources(node, sources) {
    node.innerHTML = "";
    (sources || []).forEach((s) => {
      const a = document.createElement(s.url ? "a" : "div");
      a.className = "src";
      if (s.url) { a.href = s.url; a.target = "_blank"; a.rel = "noopener noreferrer"; }
      const title = s.kind === "doc" ? s.file : s.label || s.url;
      const sub = s.kind === "doc" ? (s.pages && s.pages.length ? "p. " + [].concat(s.pages).join(", ") : "Your document") : (() => { try { return new URL(s.url).hostname; } catch { return "Web"; } })();
      a.innerHTML = `<b>${esc(title || "Source")}</b><span>${esc(sub)}</span>`;
      node.appendChild(a);
    });
  }
  function setBusy(b) {
    el.send.hidden = b;
    el.stop.hidden = !b;
  }

  async function ask(text) {
    if (!el.key.value.trim()) { el.key.focus(); el.key.placeholder = "Paste your Gemini key first"; return; }
    await ensureSession();
    app.classList.add("has-thread");
    const turn = document.createElement("div");
    turn.className = "turn";
    turn.innerHTML = `<h2 class="ask"></h2><div class="status">Starting…</div><div class="sources"></div><div class="answer"></div>`;
    turn.querySelector(".ask").textContent = text;
    el.thread.appendChild(turn);
    recent.push({ q: text, node: turn });
    renderRecent();
    el.scroll.scrollTop = el.scroll.scrollHeight;

    const status = turn.querySelector(".status");
    const srcNode = turn.querySelector(".sources");
    const ansNode = turn.querySelector(".answer");
    controller = new AbortController();
    setBusy(true);
    try {
      const r = await fetch("/api/chat", {
        method: "POST",
        headers: headers({ "Content-Type": "application/json" }),
        body: JSON.stringify({ message: text }),
        signal: controller.signal,
      });
      if (!r.ok || !r.body) {
        const j = await r.json().catch(() => ({}));
        throw new Error(j.detail || "Request failed (" + r.status + ")");
      }
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, i);
          buf = buf.slice(i + 2);
          let ev = "message", data = "";
          block.split("\n").forEach((l) => {
            if (l.startsWith("event:")) ev = l.slice(6).trim();
            else if (l.startsWith("data:")) data += l.slice(5).trim();
          });
          let p = data;
          try { p = JSON.parse(data); } catch {}
          if (ev === "status") status.textContent = typeof p === "string" ? p : p.text || p.message || "Working…";
          else if (ev === "final") {
            const md = typeof p === "string" ? p : p.markdown || p.answer || p.text || "";
            renderAnswer(ansNode, md);
            renderSources(srcNode, p.sources);
            status.classList.add("done");
            status.textContent = "Done";
            const acts = document.createElement("div");
            acts.className = "acts";
            acts.innerHTML = '<button>Copy</button>';
            acts.firstChild.onclick = () => navigator.clipboard.writeText(md);
            turn.appendChild(acts);
          } else if (ev === "error") {
            status.remove();
            ansNode.innerHTML = `<div class="err">${esc(typeof p === "string" ? p : p.message || p.detail || "Something went wrong")}</div>`;
          }
        }
        el.scroll.scrollTop = el.scroll.scrollHeight;
      }
    } catch (e) {
      status.remove();
      if (e.name !== "AbortError") ansNode.innerHTML = `<div class="err">${esc(e.message)}</div>`;
      else ansNode.innerHTML = '<div class="status done">Stopped</div>';
    } finally {
      setBusy(false);
      controller = null;
    }
  }

  el.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const t = el.q.value.trim();
    if (!t || controller) return;
    el.q.value = "";
    el.q.style.height = "auto";
    ask(t);
  });
  el.q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); el.form.requestSubmit(); }
  });
  el.q.addEventListener("input", () => {
    el.q.style.height = "auto";
    el.q.style.height = Math.min(el.q.scrollHeight, 180) + "px";
  });
  el.stop.onclick = () => controller && controller.abort();

  el.newChat.onclick = async () => {
    if (controller) controller.abort();
    try { await fetch("/api/chat", { method: "DELETE", headers: headers() }); } catch {}
    el.thread.innerHTML = "";
    recent.length = 0;
    renderRecent();
    app.classList.remove("has-thread");
    el.q.focus();
  };
  el.burger.onclick = () => el.side.classList.toggle("open");
  el.scroll.addEventListener("click", () => el.side.classList.remove("open"));

  loadLibrary();
})();
