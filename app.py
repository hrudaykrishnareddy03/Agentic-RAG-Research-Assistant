import threading
import traceback
import uuid
import gradio as gr
from library import embeddings, get_session, sync_library
from agent import run_turn, friendly_error

# Load the embedding model in the background so the first upload is not slow.
threading.Thread(target=embeddings, daemon=True).start()

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill="#f6f4ee",
    body_text_color="#1d1c1a",
    background_fill_primary="#fbfaf6",
    background_fill_secondary="#f0ede4",
    block_background_fill="#fbfaf6",
    block_border_color="#d8d4c8",
    block_border_width="1px",
    block_shadow="none",
    border_color_primary="#d8d4c8",
    input_background_fill="#ffffff",
    input_border_color="#cfcabb",
    input_shadow="none",
    input_shadow_focus="none",
    button_primary_background_fill="#2e5b46",
    button_primary_background_fill_hover="#264c3a",
    button_primary_text_color="#ffffff",
    button_primary_border_color="#2e5b46",
    button_secondary_background_fill="#f0ede4",
    button_secondary_border_color="#cfcabb",
    button_secondary_text_color="#1d1c1a",
    link_text_color="#2e5b46",
    link_text_color_hover="#264c3a",
    link_text_color_active="#2e5b46",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
.gradio-container {max-width: 1180px !important;}
.masthead {display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap;
           padding: 6px 0 14px; margin-bottom: 14px;
           border-bottom: 1px solid var(--border-color-primary);}
.masthead .mark {font-family: "Source Serif 4", Georgia, serif; font-size: 1.55rem;
                 font-weight: 600; letter-spacing: -0.01em;}
.masthead .tag {color: var(--body-text-color-subdued); font-size: .92rem;}
.label {font-family: var(--font-mono); font-size: 11px; letter-spacing: .09em;
        text-transform: uppercase; color: var(--body-text-color-subdued); margin: 14px 0 6px;}
.hint {font-size: 12.5px; line-height: 1.5; margin: 6px 0 0;
       color: var(--body-text-color-subdued);}
#library-status {font-size: 13px; color: var(--body-text-color-subdued);}
.foot {font-size: 12px; margin-top: 16px; padding-top: 10px;
       color: var(--body-text-color-subdued);
       border-top: 1px solid var(--border-color-primary);}
"""

MASTHEAD = ('<div class="masthead"><span class="mark">ResearchPilot</span>'
            '<span class="tag">Ask questions of your documents and the open web. '
            'Each answer lists what it consulted.</span></div>')

FOOT = ('<div class="foot">Answers are written by a language model from the sources listed '
        'under each reply. Check anything important yourself.</div>')

EXAMPLES = [
    "What are the main trade-offs between retrieval-augmented generation and fine-tuning?",
    "Summarise recent progress on small language models, with sources.",
    "What does the uploaded paper conclude, and do more recent results agree?",
]


def on_files(files, sid):
    if not sid:
        return "The session is still starting. Reload the page."
    return sync_library(sid, files)


def respond(message, chat, api_key, sid):
    chat = list(chat or [])
    message = (message or "").strip()
    if not message:
        yield chat, ""
        return
    if not sid:
        gr.Warning("The session is still starting. Reload the page.")
        yield chat, message
        return
    if not (api_key or "").strip():
        gr.Warning("Add your Gemini API key in the left panel first.")
        yield chat, message
        return

    session = get_session(sid)
    chat.append({"role": "user", "content": message})
    chat.append({"role": "assistant", "content": "_Working on it_"})
    yield chat, ""

    steps = []
    try:
        for kind, text in run_turn(session, message, api_key.strip()):
            if kind == "status":
                steps.append(text)
                chat[-1]["content"] = "\n\n".join(f"_{s}_" for s in steps[-4:])
            else:
                chat[-1]["content"] = text
            yield chat, ""
    except Exception as e:
        traceback.print_exc()
        chat[-1]["content"] = friendly_error(e)
        yield chat, ""


def new_conversation(sid):
    if sid:
        s = get_session(sid)
        s["history"], s["evidence"] = [], []
    return [], ""


with gr.Blocks(title="ResearchPilot") as demo:
    sid = gr.State("")
    gr.HTML(MASTHEAD)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=280):
            gr.HTML('<div class="label">Gemini API key</div>')
            api_key = gr.Textbox(type="password", show_label=False, container=False,
                                 placeholder="Paste your key")
            gr.HTML('<p class="hint">Free from '
                    '<a href="https://aistudio.google.com/apikey" target="_blank">Google AI Studio</a>. '
                    'Used for your requests only and never stored.</p>')
            gr.HTML('<div class="label">Library</div>')
            files = gr.File(file_count="multiple", file_types=[".pdf"],
                            show_label=False, height=150)
            library_md = gr.Markdown("No documents loaded. Answers will come from web search.",
                                     elem_id="library-status")
            new_btn = gr.Button("New conversation", size="sm")

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                show_label=False, height=560, layout="panel",
                placeholder="Ask a question. Add PDFs in the library to search them, "
                            "otherwise I will search the web.")
            with gr.Row():
                msg = gr.Textbox(show_label=False, container=False, scale=6, lines=1,
                                 max_lines=4, placeholder="Ask a question")
                send = gr.Button("Send", variant="primary", scale=1)
            gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[msg], label="Examples")

    gr.HTML(FOOT)

    send.click(respond, [msg, chatbot, api_key, sid], [chatbot, msg])
    msg.submit(respond, [msg, chatbot, api_key, sid], [chatbot, msg])
    files.change(on_files, [files, sid], [library_md])
    new_btn.click(new_conversation, [sid], [chatbot, msg])
    demo.load(lambda: uuid.uuid4().hex, None, sid)

demo.queue(default_concurrency_limit=4, max_size=20)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)