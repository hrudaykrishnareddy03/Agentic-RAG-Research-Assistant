import os
import threading
import time

import gradio as gr

import library
from agent import friendly_error, run_turn
from config import MODEL

# background jobs: load the embedding model early, and delete idle sessions
threading.Thread(target=library.embeddings, daemon=True).start()


def janitor():
    while True:
        time.sleep(300)
        for _ in library.purge():
            pass


threading.Thread(target=janitor, daemon=True).start()


def get_session(sid):
    """Return (sid, session). Creates a new session if needed."""
    if not sid or not library.get_session(sid):
        sid = library.new_session()
    return sid, library.get_session(sid)


def library_text(s):
    if not s["files"]:
        return "No documents loaded."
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


def sources_text(sources):
    lines = []
    for src in sources:
        if src["kind"] == "doc":
            pages = ", ".join(str(p) for p in src["pages"])
            lines.append(f"- 📄 {src['file']} (p. {pages})")
        else:
            label = (src["label"] or src["url"]).replace("[", "(").replace("]", ")")
            lines.append(f"- 🌐 [{label}]({src['url']})")
    return "\n\n**Sources**\n" + "\n".join(lines) if lines else ""


def ask(message, chat, key, use_docs, use_web, sid):
    message = (message or "").strip()
    key = (key or "").strip() or os.environ.get("GOOGLE_API_KEY", "")
    sid, s = get_session(sid)
    chat = chat or []
    if not message:
        yield chat, "", sid
        return
    if not key:
        yield chat + [{"role": "assistant", "content": "Paste your Gemini API key first."}], message, sid
        return
    if not (use_docs or use_web):
        yield chat + [{"role": "assistant", "content": "Turn on Documents or Web (or both)."}], message, sid
        return
    if not s["busy"].acquire(blocking=False):
        yield chat, message, sid  # still answering the previous question
        return
    chat = chat + [{"role": "user", "content": message}]
    try:
        for item in run_turn(s, message, key, use_docs, use_web):
            if item[0] == "status":
                yield chat + [{"role": "assistant", "content": f"*{item[1]}*"}], "", sid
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


with gr.Blocks(title="ResearchPilot") as demo:
    sid = gr.State("")
    gr.Markdown("# 🔎 ResearchPilot\nAgentic RAG assistant. Upload PDFs and it answers from them, "
                "otherwise it searches the web. Answers are cited and fact-checked.")
    with gr.Row():
        with gr.Column(scale=1):
            key = gr.Textbox(label="Gemini API key", type="password", placeholder="Paste your key",
                             info="Used only for your questions, never stored. Free key: aistudio.google.com/apikey")
            files = gr.File(label="PDF documents (up to 3)", file_count="multiple", file_types=[".pdf"])
            status = gr.Markdown("No documents loaded.")
            use_docs = gr.Checkbox(label="Search my documents", value=True)
            use_web = gr.Checkbox(label="Search the web", value=True)
            clear = gr.Button("New chat")
            gr.Markdown(f"Model: `{MODEL}`")
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=520, label="Chat")
            box = gr.Textbox(placeholder="Ask anything. Your documents are used first, the web otherwise.",
                             show_label=False)
            with gr.Row():
                send = gr.Button("Send", variant="primary")
                stop = gr.Button("Stop")

    files.change(sync_library, [files, sid], [sid, status])
    inputs = [box, chatbot, key, use_docs, use_web, sid]
    outputs = [chatbot, box, sid]
    e1 = box.submit(ask, inputs, outputs)
    e2 = send.click(ask, inputs, outputs)
    stop.click(None, cancels=[e1, e2])
    clear.click(new_chat, [sid], [chatbot, sid])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch(server_port=7860)