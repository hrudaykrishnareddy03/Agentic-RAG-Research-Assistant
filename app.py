import gradio as gr

from config import validate_settings
from rag_pipeline import answer_question


def run_research(question, pdf_file):
    question = (question or "").strip()
    if not question:
        return "Please enter a research question."

    try:
        validate_settings()
        result = answer_question(question=question, pdf_path=pdf_file)
        return result
    except Exception as exc:
        # Keep detailed tracebacks in the Space logs, not in the public UI.
        print(f"Application error: {type(exc).__name__}: {exc}")
        return (
            "Something went wrong while processing your request. "
            "Please check the Space logs or verify that the required API "
            "secrets are configured."
        )


with gr.Blocks(title="ResearchPilot AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # ResearchPilot AI
        ### Multi-tool Agentic RAG Research Assistant

        Ask a question, optionally upload a PDF, and receive an answer
        grounded in document passages or current web search results.
        A separate critic checks the draft against the retrieved evidence.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            question = gr.Textbox(
                label="Research question",
                placeholder="What are the key findings in this document?",
                lines=4,
            )
            pdf_file = gr.File(
                label="Optional PDF document",
                file_types=[".pdf"],
                type="filepath",
            )
            submit = gr.Button("Research", variant="primary")

        with gr.Column(scale=3):
            answer = gr.Markdown(
                label="Research answer",
                value="Your research answer will appear here.",
            )

    submit.click(
        fn=run_research,
        inputs=[question, pdf_file],
        outputs=answer,
    )
    question.submit(
        fn=run_research,
        inputs=[question, pdf_file],
        outputs=answer,
    )

    gr.Markdown(
        """
        ---
        **Note:** AI-generated answers can contain errors. Always inspect
        the cited sources before relying on important information.
        """
    )


if __name__ == "__main__":
    demo.queue().launch()
