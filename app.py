import html
import os
import threading
import time
from urllib.parse import urlparse

import gradio as gr

import library
from agent import friendly_error, run_turn
from config import MAX_FILES, MODEL

# ZeroGPU Spaces refuse to start unless the app has at least one @spaces.GPU function.
# This app never needs a GPU (Gemini runs through the API), so this is a harmless no-op
# that is simply skipped when running locally or on CPU hardware.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return True
except ImportError:
    pass

# background jobs: load the embedding model early, and delete idle sessions
threading.Thread(target=library.embeddings, daemon=True).start()


def janitor():
    while True:
        time.sleep(300)
        for _ in library.purge():
            pass


threading.Thread(target=janitor, daemon=True).start()


# --------------------------------------------------------------------------- #
# Backend glue (same behaviour as before)
# --------------------------------------------------------------------------- #

def get_session(sid):
    """Return (sid, session). Creates a new session if needed."""
    if not sid or not library.get_session(sid):
        sid = library.new_session()
    return sid, library.get_session(sid)


def library_text(s):
    if not s["files"]:
        return "No documents loaded yet."
    return "Loaded: " + ", ".join(s["files"])


def sync_library(files, sid):
    """Make the library match the files shown in the upload box."""
    sid, s = get_session(sid)
    paths = {os.path.basename(p): p for p in (files or [])}
    errors = []
    with s["lib_lock"]:
        for name in list(s["files"]):
            if name not in paths:
                library.remove_file(s, name)
        for name, path in paths.items():
            if name not in s["files"]:
                try:
                    library.add_pdf(s, name, path)
                except ValueError as e:
                    errors.append(f"{name}: {e}")
                except Exception:
                    errors.append(f"{name}: could not read this PDF")
    text = library_text(s)
    if errors:
        text += "\n\n" + "\n".join(errors)
    return sid, text


def add_files(new, current):
    """The '+' button in the composer adds PDFs to the library list."""
    merged = {os.path.basename(p): p for p in (current or [])}
    for p in new or []:
        merged[os.path.basename(p)] = p
    return list(merged.values())


def sources_text(sources):
    """Source chips shown under an answer. Everything from the web is escaped."""
    chips = []
    for src in sources:
        if src["kind"] == "doc":
            pages = ", ".join(str(p) for p in src["pages"])
            chips.append(
                f'<span class="src src-doc"><b>PDF</b>{html.escape(src["file"])}'
                f'<small>p. {html.escape(pages)}</small></span>'
            )
        else:
            url = src["url"] or ""
            if urlparse(url).scheme not in ("http", "https"):
                continue
            host = urlparse(url).netloc.removeprefix("www.")
            label = html.escape(src["label"] or host or url)
            chips.append(
                f'<a class="src src-web" href="{html.escape(url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer"><b>WEB</b>{label}'
                f'<small>{html.escape(host)}</small></a>'
            )
    if not chips:
        return ""
    return '\n\n<div class="sources-label">Sources</div><div class="sources">' + "".join(chips) + "</div>"


def status_html(text):
    return f'<div class="status"><span class="pulse"></span>{html.escape(text)}</div>'


def ask(message, chat, key, use_docs, use_web, sid):
    message = (message or "").strip()
    key = (key or "").strip() or os.environ.get("GOOGLE_API_KEY", "")
    sid, s = get_session(sid)
    chat = chat or []
    if not message:
        yield chat, "", sid
        return
    if not key:
        yield chat + [{"role": "assistant", "content": "Add your Gemini API key first (bottom left)."}], message, sid
        return
    if not (use_docs or use_web):
        yield chat + [{"role": "assistant", "content": "Turn on **Documents** or **Web** (or both)."}], message, sid
        return
    if not s["busy"].acquire(blocking=False):
        yield chat, message, sid  # still answering the previous question
        return
    chat = chat + [{"role": "user", "content": message}]
    try:
        for item in run_turn(s, message, key, use_docs, use_web):
            if item[0] == "status":
                yield chat + [{"role": "assistant", "content": status_html(item[1])}], "", sid
            else:
                answer = item[1] + sources_text(item[2])
                yield chat + [{"role": "assistant", "content": answer}], "", sid
    except Exception as e:
        yield chat + [{"role": "assistant", "content": friendly_error(e)}], "", sid
    finally:
        s["busy"].release()


def new_chat(sid):
    sid, s = get_session(sid)
    s["history"], s["evidence"] = [], []
    return [], sid


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #

def stage(chat):
    """Show the centred landing view until the first message, then the chat view."""
    empty = not chat
    return gr.update(visible=empty), gr.update(visible=not empty), gr.update(visible=empty)


def ask_ui(message, chat, key, use_docs, use_web, sid):
    for chat_out, box_out, sid_out in ask(message, chat, key, use_docs, use_web, sid):
        hero, chat_vis, below = stage(chat_out)
        yield gr.update(value=chat_out, visible=chat_vis["visible"]), box_out, sid_out, hero, below


def new_chat_ui(sid):
    chat, sid = new_chat(sid)
    hero, chat_vis, below = stage(chat)
    return gr.update(value=chat, visible=chat_vis["visible"]), "", sid, hero, below


def toggle(on):
    on = not on
    return on, gr.update(variant="primary" if on else "secondary")


LOGO = """
<svg viewBox="0 0 48 48" width="{s}" height="{s}" fill="none" stroke="currentColor"
     stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="24" cy="24" r="17"/>
  <path d="M24 3v8M24 37v8M3 24h8M37 24h8" opacity=".55"/>
  <path d="M31.5 16.5 27 27l-10.5 4.5L21 21z" fill="currentColor" fill-opacity=".18"/>
  <circle cx="24" cy="24" r="1.6" fill="currentColor" stroke="none"/>
</svg>
"""

BRAND = f'<div class="brand">{LOGO.format(s=26)}<span>ResearchPilot</span></div>'
HERO = (f'<div class="hero-inner"><div class="hero-mark">{LOGO.format(s=54)}</div>'
        '<h1 class="hero-title">What do you want to know?</h1>'
        '<p class="hero-sub">Ask anything. Your PDFs come first, the web fills the gaps, '
        'and every answer is cited and fact-checked.</p></div>')
HOW = ('<div class="how"><b>Agentic RAG</b>'
       '<span>Reads your PDFs first, searches the web when needed, then fact-checks the answer '
       'against its sources.</span></div>')
FOOTER = '<div class="foot">Your Gemini key is used only for your questions and is never stored.</div>'

# --------------------------------------------------------------------------- #
# Theme + CSS (dark, Perplexity-like)
# --------------------------------------------------------------------------- #

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#191a1b", body_background_fill_dark="#191a1b",
    background_fill_primary="#191a1b", background_fill_primary_dark="#191a1b",
    background_fill_secondary="#202224", background_fill_secondary_dark="#202224",
    body_text_color="#e8e8e6", body_text_color_dark="#e8e8e6",
    border_color_primary="#2e3033", border_color_primary_dark="#2e3033",
    block_background_fill="transparent", block_background_fill_dark="transparent",
    block_border_width="0px", block_shadow="none",
    input_background_fill="#202224", input_background_fill_dark="#202224",
    input_border_color="#2e3033", input_border_color_dark="#2e3033",
    button_primary_background_fill="#2a2d30", button_primary_background_fill_dark="#2a2d30",
    button_primary_text_color="#e8e8e6", button_primary_text_color_dark="#e8e8e6",
    button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
    button_secondary_text_color="#9a9c9f", button_secondary_text_color_dark="#9a9c9f",
)

FORCE_DARK_JS = "() => { document.body.classList.add('dark'); }"

CSS = """
:root, .dark, body, .gradio-container {
  --rp-bg:#191a1b; --rp-panel:#202224; --rp-raise:#2a2d30; --rp-line:#2e3033;
  --rp-text:#e8e8e6; --rp-mute:#8b8d90; --rp-accent:#20b8cd;
}
body, .gradio-container { background: var(--rp-bg) !important; color: var(--rp-text); }
.gradio-container { max-width: none !important; padding: 0 !important; }
footer { display: none !important; }
.gap, .form, .block { gap: 0 !important; }

/* ---------- sidebar ---------- */
.sidebar, [class*="sidebar"] { background: var(--rp-bg) !important; }
.sidebar { border-right: 1px solid var(--rp-line) !important; }
.sidebar .sidebar-content { padding: 18px 14px !important; gap: 6px !important; }
.brand { display:flex; align-items:center; gap:10px; font-size:19px; font-weight:600;
         letter-spacing:-.01em; padding:2px 6px 14px; color:var(--rp-text); }
.brand svg { color: var(--rp-accent); }

#new-chat { justify-content:flex-start; background:transparent !important; border:0 !important;
            color:var(--rp-text) !important; padding:9px 10px !important; font-weight:500; }
#new-chat::before { content:"+"; font-size:20px; line-height:1; margin-right:12px; color:var(--rp-mute); }
#new-chat:hover { background: var(--rp-panel) !important; }

.side-label { color:var(--rp-mute); font-size:13px; padding:18px 10px 6px; }
#lib-files { min-height:0 !important; }
#lib-files .wrap, #lib-files [data-testid="file-upload"] { min-height:84px !important; font-size:13px; }
#lib-files, #lib-files > div { background: var(--rp-panel) !important; border:1px dashed var(--rp-line) !important;
                               border-radius:14px !important; }
#lib-status, #lib-status * { color:var(--rp-mute) !important; font-size:12.5px; }
#lib-status { padding:6px 10px; }
#lib-status p { margin:0; }

.how { display:flex; flex-direction:column; gap:6px; margin:18px 4px 0; padding:14px 14px 16px;
       border:1px solid var(--rp-line); border-radius:16px; font-size:13px; color:var(--rp-mute);
       background: radial-gradient(120% 140% at 100% 0%, rgba(32,184,205,.16), transparent 55%), var(--rp-panel); }
.how b { color:var(--rp-text); font-size:14px; }

#open-key { justify-content:flex-start; margin-top:auto; background:transparent !important;
            border:0 !important; color:var(--rp-text) !important; padding:10px !important; }
#open-key::before { content:""; width:22px; height:22px; margin-right:10px; border-radius:50%;
                    border:2px solid var(--rp-accent); box-sizing:border-box; display:inline-block; }
#open-key:hover { background: var(--rp-panel) !important; }
.model-tag { color:var(--rp-mute); font-size:12px; padding:0 10px 4px; }

/* ---------- key popup (top right) ---------- */
#key-card { position:fixed !important; top:22px; right:26px; width:min(390px, calc(100vw - 32px));
            z-index:60; background:#1f2123 !important; border:1px solid var(--rp-line) !important;
            border-radius:16px !important; box-shadow:0 18px 48px rgba(0,0,0,.55); padding:14px 16px 16px !important; }
#key-card { gap:10px !important; }
#key-card .block, #key-card .form { background:transparent !important; border:0 !important; box-shadow:none !important; padding:0 !important; }
#key-card .key-head { display:flex !important; flex-wrap:nowrap !important; justify-content:space-between; align-items:center; }
#key-card .key-head > * { min-width:0 !important; }
#key-card .key-head > *:first-child { flex:1 1 auto !important; }
#key-title { font-weight:600; font-size:15px; white-space:nowrap; }
#key-close { flex:0 0 30px !important; min-width:30px !important; width:30px !important; height:30px; padding:0 !important; border:0 !important;
             background:transparent !important; color:var(--rp-mute) !important; font-size:16px; }
#key-box textarea, #key-box input { background:#191a1b !important; border:1px solid var(--rp-line) !important;
                                   border-radius:12px !important; color:var(--rp-text) !important; }
#key-box label span { color:var(--rp-mute) !important; font-size:12.5px !important; }

/* ---------- main column ---------- */
#main { height:calc(100vh - 32px); min-height:0; overflow:hidden; display:flex !important; flex-direction:column;
        padding:0 28px 14px; gap:0 !important; }
#hero { display:flex !important; flex-direction:column; align-items:center; justify-content:flex-end;
        flex:1 1 0; min-height:0; padding-bottom:30px; }
#hero > * { width:100%; }
#below { flex:1.25 1 0; min-height:0; }
.hero-inner { display:flex; flex-direction:column; align-items:center; text-align:center; width:100%; }
.hero-mark { color: var(--rp-text); margin-bottom:14px; }
.hero-title { font-size:clamp(28px, 3.2vw, 40px); font-weight:500; letter-spacing:-.02em; margin:0 0 10px; }
.hero-sub { color:var(--rp-mute); font-size:15px; max-width:520px; margin:0; line-height:1.5; }

#chat { flex:1 1 0 !important; min-height:0 !important; height:auto !important; max-width:820px; width:100%;
        margin:0 auto; background:transparent !important; border:0 !important; padding-top:26px; overflow:auto; }
#chat .icon-button-wrapper, #chat .avatar-container, #chat button.copy-button { display:none !important; }
#chat .wrapper, #chat .panel-wrap, #chat .message-wrap, #chat .message-row, #chat .flex-wrap,
#chat .message, #chat .panel-full-width, #chat .user, #chat .bot {
  background:transparent !important; border:0 !important; box-shadow:none !important; }
#chat .message-row { padding:0 !important; margin:0 !important; }
#chat .bot-row { padding-bottom:30px !important; }
#chat .message-content, #chat .md, #chat .prose, #chat [data-testid="user"], #chat [data-testid="bot"] {
  background:transparent !important; opacity:1 !important; }
#chat .prose, #chat .prose p, #chat .prose li { color:var(--rp-text) !important; }
#chat .user-row, #chat .user-row * { opacity:1 !important; color:#f4f4f2 !important; }
#chat .prose a.src { color:var(--rp-text) !important; }
#chat .bot-row .prose { font-size:15.5px; line-height:1.75; }
#chat .user-row .prose, #chat .user-row .prose p { font-size:26px !important; font-weight:500; line-height:1.3;
                                                    letter-spacing:-.015em; margin:12px 0 18px; }
#chat .prose a { color: var(--rp-accent) !important; }

.status { display:flex; align-items:center; gap:10px; color:var(--rp-mute); font-size:14.5px; }
.pulse { width:9px; height:9px; border-radius:50%; background:var(--rp-accent); display:inline-block;
         animation: rp-pulse 1.3s ease-in-out infinite; }
@keyframes rp-pulse { 0%,100% { opacity:.25; transform:scale(.8);} 50% { opacity:1; transform:scale(1.15);} }

.sources-label { margin-top:22px; font-size:12.5px; letter-spacing:.06em; text-transform:uppercase; color:var(--rp-mute); }
.sources { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
.src { display:inline-flex; align-items:center; gap:8px; max-width:100%; padding:7px 12px; border-radius:12px;
       background:var(--rp-panel); border:1px solid var(--rp-line); color:var(--rp-text) !important;
       font-size:13px; text-decoration:none !important; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
.src b { font-size:10px; letter-spacing:.08em; color:var(--rp-accent); }
.src small { color:var(--rp-mute); font-size:12px; }
a.src:hover { border-color:var(--rp-accent); }

/* ---------- composer ---------- */
#composer { width:min(800px, 100%); flex:0 0 auto !important; margin:0 auto; background:var(--rp-panel) !important;
            border:1px solid var(--rp-line) !important; border-radius:24px !important; padding:14px 14px 12px !important;
            gap:8px !important; box-shadow:0 8px 30px rgba(0,0,0,.28); }
#composer:focus-within { border-color:#3a3d41 !important; }
#composer > * { width:100%; }
#ask-box, #ask-box * { background:transparent !important; border:0 !important; box-shadow:none !important; }
#ask-box textarea { font-size:17px !important; color:var(--rp-text) !important; padding:6px 8px !important; }
#ask-box textarea::placeholder { color:#6f7276; }
#tools { align-items:center !important; gap:8px !important; flex-wrap:nowrap !important; }
#tools > * { flex:0 0 auto !important; min-width:0 !important; }
#model-wrap { width:max-content !important; min-width:0 !important; flex:0 0 auto !important; margin-left:auto !important; }
.rbtn { min-width:0 !important; border-radius:999px !important; }
#plus { width:36px; height:36px; padding:0 !important; border:0 !important; background:transparent !important;
        color:var(--rp-mute) !important; font-size:22px; }
#plus:hover { background:var(--rp-raise) !important; color:var(--rp-text) !important; }
.chip { height:36px; padding:0 16px !important; border:1px solid var(--rp-line) !important; font-size:14px !important;
        background:transparent !important; color:var(--rp-mute) !important; }
.chip.primary { background:var(--rp-raise) !important; color:var(--rp-text) !important; border-color:#3b3e42 !important; }
.chip.primary::before { content:"\\2713"; color:var(--rp-accent); margin-right:7px; font-size:13px; }
#model-tag { color:var(--rp-mute); font-size:14px; padding:0 6px; white-space:nowrap; }
#stop { width:36px; height:36px; padding:0 !important; border:0 !important; background:transparent !important;
        color:var(--rp-mute) !important; font-size:15px; }
#send { width:40px; height:40px; padding:0 !important; background:#f2f2f0 !important; color:#111 !important;
        border:0 !important; font-size:19px; font-weight:700; }
#send:hover { background:#fff !important; }
.foot { text-align:center; color:#6f7276; font-size:12.5px; padding:14px 0 2px; }

@media (max-width: 720px) { #main { padding:0 12px 10px; } #model-tag { display:none; } }
"""

# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #

with gr.Blocks(title="ResearchPilot", fill_height=True, fill_width=True) as demo:
    sid = gr.State("")
    docs_on = gr.State(True)
    web_on = gr.State(True)

    # left panel: brand, new chat, document library
    with gr.Sidebar(position="left", open=True, width=310):
        gr.HTML(BRAND)
        new_btn = gr.Button("New chat", elem_id="new-chat")
        gr.HTML(f'<div class="side-label">Library · up to {MAX_FILES} PDFs</div>')
        files = gr.File(label="PDF documents", show_label=False, file_count="multiple",
                        file_types=[".pdf"], elem_id="lib-files", height=120)
        status = gr.Markdown("No documents loaded yet.", elem_id="lib-status")
        gr.HTML(HOW)
        open_key = gr.Button("Gemini API key", elem_id="open-key")
        gr.HTML(f'<div class="model-tag">Model · {html.escape(MODEL)}</div>')

    # floating key popup (top right)
    with gr.Column(elem_id="key-card", visible=not os.environ.get("GOOGLE_API_KEY")) as key_card:
        with gr.Row(elem_classes="key-head"):
            gr.HTML('<div id="key-title">Add your Gemini API key</div>')
            key_close = gr.Button("\u2715", elem_id="key-close")
        key = gr.Textbox(label="Gemini API key", type="password", placeholder="Paste your key",
                         info="Used only for your questions, never stored. Free key: aistudio.google.com/apikey",
                         elem_id="key-box")

    # main stage
    with gr.Column(elem_id="main"):
        with gr.Column(elem_id="hero") as hero:
            gr.HTML(HERO)
        chatbot = gr.Chatbot(elem_id="chat", show_label=False, layout="panel", visible=False,
                             buttons=[], height=None)

        with gr.Column(elem_id="composer"):
            box = gr.Textbox(placeholder="Ask anything\u2026", show_label=False, container=False,
                             lines=1, max_lines=6, autofocus=True, elem_id="ask-box")
            with gr.Row(elem_id="tools"):
                plus = gr.UploadButton("+", file_types=[".pdf"], file_count="multiple",
                                       elem_id="plus", elem_classes="rbtn")
                docs_btn = gr.Button("Documents", variant="primary", elem_classes=["rbtn", "chip"])
                web_btn = gr.Button("Web", variant="primary", elem_classes=["rbtn", "chip"])
                gr.HTML(f'<span id="model-tag">{html.escape(MODEL)}</span>', elem_id="model-wrap")
                stop = gr.Button("\u25a0", elem_id="stop", elem_classes="rbtn")
                send = gr.Button("\u2191", elem_id="send", elem_classes="rbtn")

        below = gr.HTML(FOOTER, elem_id="below")

    # wiring
    files.change(sync_library, [files, sid], [sid, status])
    plus.upload(add_files, [plus, files], files)
    docs_btn.click(toggle, docs_on, [docs_on, docs_btn])
    web_btn.click(toggle, web_on, [web_on, web_btn])

    inputs = [box, chatbot, key, docs_on, web_on, sid]
    outputs = [chatbot, box, sid, hero, below]
    e1 = box.submit(ask_ui, inputs, outputs)
    e2 = send.click(ask_ui, inputs, outputs)
    stop.click(None, cancels=[e1, e2])
    new_btn.click(new_chat_ui, [sid], outputs)

    key_close.click(lambda: gr.update(visible=False), None, key_card)
    key.submit(lambda: gr.update(visible=False), None, key_card)
    open_key.click(lambda: gr.update(visible=True), None, key_card)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch(
        server_port=7860, theme=THEME, css=CSS, js=FORCE_DARK_JS,
    )