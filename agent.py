"""Agentic RAG turn: decide docs vs web, answer with citations, then fact-check."""
import difflib
import os
import re

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from config import HISTORY_TURNS, MAX_WEB_SEARCHES, make_llm
from library import search_library

SYSTEM = """You are ResearchPilot, a careful research assistant.
- If the user has uploaded documents, call search_documents FIRST and answer from them.
- Use web_search when there are no documents, when the documents do not contain the answer, or when the question needs current information.
- Never invent facts. If the evidence does not answer the question, say so plainly.
- Cite evidence inline with its number like [1] or [2]. Every factual claim needs a citation.
- Keep answers clear and well structured. Use short paragraphs and lists where helpful."""


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    return str(content or "")


def friendly_error(e: Exception) -> str:
    m = str(e)
    if "429" in m or "RESOURCE_EXHAUSTED" in m:
        return "Gemini rate limit reached on your key. Wait about a minute and try again."
    if "API key" in m or "API_KEY_INVALID" in m or "401" in m or "403" in m:
        return "Gemini rejected the API key. Check that it is correct."
    if "404" in m or "NOT_FOUND" in m:
        return "The configured Gemini model is not available. Set GEMINI_MODEL to a current model."
    if "timeout" in m.lower() or "timed out" in m.lower():
        return "The model took too long to respond. Please try again."
    return "Something went wrong: " + m[:200]


def build_tools(session):
    counter = {"web": 0}

    def add(kind, **info):
        session["evidence"].append({"kind": kind, **info})
        return len(session["evidence"])

    @tool
    def search_documents(query: str) -> str:
        """Search the user's uploaded documents. Use this first when documents exist."""
        hits = search_library(session, query)
        if not hits:
            return "No uploaded documents, or nothing relevant found."
        out = []
        for d in hits:
            n = add("doc", file=d.metadata["file"], page=d.metadata["page"], text=d.page_content)
            out.append(f"[{n}] ({d.metadata['file']}, p.{d.metadata['page']}) {d.page_content}")
        return "\n\n".join(out)

    @tool
    def web_search(query: str) -> str:
        """Search the web for current or general information."""
        if counter["web"] >= MAX_WEB_SEARCHES:
            return "Web search limit reached for this question. Answer with what you have."
        counter["web"] += 1
        key = os.environ.get("TAVILY_API_KEY")
        if not key:
            return "Web search is not configured on this server."
        from tavily import TavilyClient
        try:
            res = TavilyClient(api_key=key).search(query, max_results=3, timeout=20)
        except Exception as e:
            return f"Web search failed: {str(e)[:120]}"
        out = []
        for r in res.get("results", []):
            n = add("web", label=r.get("title", ""), url=r.get("url", ""), text=r.get("content", ""))
            out.append(f"[{n}] {r.get('title','')} ({r.get('url','')}) {r.get('content','')}")
        return "\n\n".join(out) or "No web results."

    return [search_documents, web_search]


def verify(llm, answer: str, evidence: list) -> str:
    if not evidence:
        return answer
    ev = "\n\n".join(f"[{i+1}] {e['text'][:900]}" for i, e in enumerate(evidence))
    msgs = [
        SystemMessage(content="You are a strict fact-checker. Given an answer and numbered evidence, "
                      "return the answer with any claim NOT supported by the evidence removed or softened. "
                      "Keep supported claims, wording and [n] citations unchanged. Output only the answer."),
        HumanMessage(content=f"Evidence:\n{ev}\n\nAnswer:\n{answer}"),
    ]
    checked = text_of(llm.invoke(msgs).content).strip()
    if not checked:
        return answer
    if difflib.SequenceMatcher(None, answer, checked).ratio() < 0.9:
        checked += "\n\n*Note: some unsupported statements were removed after fact-checking.*"
    return checked


def group_sources(answer: str, evidence: list):
    cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)}
    items = [e for i, e in enumerate(evidence, 1) if not cited or i in cited]
    docs, web, seen = {}, [], set()
    for e in items:
        if e["kind"] == "doc":
            docs.setdefault(e["file"], set()).add(e["page"])
        elif e["url"] not in seen:
            seen.add(e["url"])
            web.append({"kind": "web", "label": e["label"], "url": e["url"]})
    out = [{"kind": "doc", "file": f, "pages": sorted(p)} for f, p in docs.items()]
    return out + web


def run_turn(session, question: str, api_key: str):
    """Generator: yields ('status', text) then ('final', markdown, sources)."""
    llm = make_llm(api_key)
    session["evidence"] = []
    agent = create_agent(llm, build_tools(session), system_prompt=SYSTEM)
    messages = list(session["history"][-HISTORY_TURNS * 2:]) + [HumanMessage(content=question)]
    note = "documents" if session["files"] else "the web"
    yield ("status", f"Searching {note}…")
    last = ""
    for chunk in agent.stream({"messages": messages}, stream_mode="updates",
                              config={"recursion_limit": 14}):
        for _node, upd in chunk.items():
            for m in (upd or {}).get("messages", []):
                calls = getattr(m, "tool_calls", None)
                if calls:
                    for c in calls:
                        q = c["args"].get("query", "")
                        label = "Reading your documents" if c["name"] == "search_documents" else "Searching the web"
                        yield ("status", f"{label}: {q}")
                elif isinstance(m, AIMessage):
                    last = text_of(m.content)
    if not last.strip():
        last = "I could not produce an answer. Please rephrase the question."
    yield ("status", "Fact-checking the answer…")
    final = verify(llm, last, session["evidence"])
    session["history"] += [HumanMessage(content=question), AIMessage(content=final)]
    yield ("final", final, group_sources(final, session["evidence"]))
