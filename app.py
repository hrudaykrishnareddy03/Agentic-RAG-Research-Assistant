"""Web interface. Run: python app.py"""
import logging
import uuid

import gradio as gr
from langgraph.checkpoint.memory import InMemorySaver

from agent import build_agent
from retrieve import SourceLibrary


class Session:
    def __init__(self):
        self.library = SourceLibrary()
        self.memory = InMemorySaver()
        self.thread_id = uuid.uuid4().hex


def add_sources(files, url, session):
    session = session or Session()
    messages = []

    jobs = [(session.library.add_file, path) for path in files or []]
    if url and url.strip():
        jobs.append((session.library.add_url, url))

    for add, value in jobs:
        try:
            messages.append(add(value))
        except Exception as error:
            logging.exception("Could not add source")
            messages.append(f"Could not add {value.split('/')[-1] or value}: {error}")

    status = "\n".join(messages) or "Choose a file or paste a link first."
    listing = "\n".join(session.library.sources)
    return session, status, listing, None, ""


def ask(question, history, use_web, session):
    session = session or Session()
    question = question.strip()
    if not question:
        return history, "", session

    config = {"configurable": {"thread_id": session.thread_id}, "recursion_limit": 15}
    try:
        agent = build_agent(session.library, use_web, session.memory)
        result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
        messages = result["messages"]
        start = max(i for i, m in enumerate(messages) if m.type == "human")
        used = sorted({m.name for m in messages[start:] if m.type == "tool"})
        labels = {"search_sources": "your sources", "tavily_search": "web"}
        looked_in = ", ".join(labels.get(name, name) for name in used) or "no search"
        answer = f"{messages[-1].text}\n\n*Looked in: {looked_in}*"
    except Exception:
        logging.exception("Agent failed")
        session.thread_id = uuid.uuid4().hex  # drop a half-finished turn
        answer = "Something went wrong and the chat memory was reset. Please ask again."

    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    return history, "", session


def clear(session):
    if session:
        session.library.delete()
    return None, [], "", ""


with gr.Blocks(title="ResearchPilot") as demo:
    gr.Markdown("# ResearchPilot\nI'm an Agentic RAG research assistant - Ask your documents. Search the web when they fall short.")
    session = gr.State(None, delete_callback=lambda s: s and s.library.delete())

    with gr.Row():
        with gr.Column(scale=1, min_width=260):   # left column:
            files = gr.File(
                label="Files (PDF, TXT, MD)",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md"],
                type="filepath",
                height=120,
            )
            url = gr.Textbox(label="Or a web page link", placeholder="https://...")
            add_button = gr.Button("Add sources", variant="huggingface")
            status = gr.Textbox(label="Status", interactive=False)
            listing = gr.Textbox(label="Your sources", interactive=False, lines=2)
            use_web = gr.Checkbox(label="Allow web search", value=True)
            clear_button = gr.Button("Clear everything", variant="huggingface")

        with gr.Column(scale=3):                  # chat column:
            chatbot = gr.Chatbot(height=520, show_label=False)
            question = gr.Textbox(show_label=False, placeholder="Ask a question and press Enter")

    add_button.click(add_sources, [files, url, session], [session, status, listing, files, url])
    question.submit(ask, [question, chatbot, use_web, session], [chatbot, question, session])
    clear_button.click(clear, [session], [session, chatbot, status, listing])


if __name__ == "__main__":
    demo.launch(
        max_file_size="20mb",
        js="() => document.body.classList.add('dark')",  # always dark
        css="""
        .dark {
            --body-background-fill: #2b2b2b;
            --background-fill-primary: #2b2b2b;
            --background-fill-secondary: #333333;
            --block-background-fill: #363636;
            --input-background-fill: #404040;
        }
        """,
    )