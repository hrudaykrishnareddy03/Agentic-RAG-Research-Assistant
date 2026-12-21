"""Agentic RAG turn: decide docs vs web, answer with citations, then fact-check."""
import difflib
import os
import re

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from config import HISTORY_TURNS, MAX_WEB_SEARCHES, make_llm, web_budget_ok
from library import search_library

SYSTEM = """You are ResearchPilot, a careful research assistant.
- If the user has uploaded documents and search_documents is available, call it FIRST and answer from them.
- Use web_search (if available) when there are no documents, when the documents do not contain the answer, or when the question needs current information.
- Only the tools you were given exist. Never invent facts. If the evidence does not answer the question, say so plainly.
- Cite evidence inline with its number like [1] or [2]. Every factual claim needs a citation.
- Evidence numbers continue across the whole chat, so reuse an earlier number only if that evidence is still the right source.
- Keep answers clear and well structured. Use short paragraphs and lists where helpful.
- For a simple greeting or small talk, just reply briefly without tools."""

CITE = re.compile(r"\[(\d{1,4})\]")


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


def build_tools(session, use_docs=True, use_web=True):
    counter = {"web": 0}

    def add(kind, **info):
        session["evidence"].append({"kind": kind, **info})
        return len(session["evidence"])  # numbers keep growing for the whole chat

    @tool
    def search_documents(query: str) -> str:
        """Search the user's uploaded documents. Use this first when documents exist."""
        hits = search_library(session, query)
        if not hits:
            return "Nothing relevant found in the uploaded documents (or none uploaded)."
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
        if not web_budget_ok():
            return "Web search is temporarily unavailable (server limit reached)."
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

    tools = []
    if use_docs:
        tools.append(search_documents)
    if use_web:
        tools.append(web_search)
    return tools


def verify(llm, answer: str, evidence: list, start: int) -> str:
    """Fact-check against the evidence the answer cites plus everything found in this turn."""
    numbers = {int(n) for n in CITE.findall(answer)} | set(range(start + 1, len(evidence) + 1))
    items = [(n, evidence[n - 1]) for n in sorted(numbers) if 1 <= n <= len(evidence)]
    if not items:
        return answer
    ev = "\n\n".join(f"[{n}] {e['text'][:1500]}" for n, e in items)
    msgs = [
        SystemMessage(content="You are a strict fact-checker. Given an answer and numbered evidence, "
                      "return the answer with any claim NOT supported by the evidence removed or softened. "
                      "Keep supported claims, wording and [n] citations unchanged. Output only the answer."),
        HumanMessage(content=f"Evidence:\n{ev}\n\nAnswer:\n{answer}"),
    ]
    try:
        checked = text_of(llm.invoke(msgs).content).strip()
    except Exception:
        return answer + "\n\n*Note: the fact-check step could not run, so this answer was not verified.*"
    if not checked:
        return answer
    if difflib.SequenceMatcher(None, answer, checked).ratio() < 0.9:
        checked += "\n\n*Note: some unsupported statements were removed after fact-checking.*"
    return checked


def group_sources(answer: str, evidence: list, start: int):
    """Sources for the answer: the ones it cites, or everything found this turn if it cites nothing."""
    cited = {int(n) for n in CITE.findall(answer)}
    numbers = sorted(cited) if cited else range(start + 1, len(evidence) + 1)
    items = [evidence[n - 1] for n in numbers if 1 <= n <= len(evidence)]
    docs, web, seen = {}, [], set()
    for e in items:
        if e["kind"] == "doc":
            docs.setdefault(e["file"], set()).add(e["page"])
        elif e["url"] not in seen:
            seen.add(e["url"])
            web.append({"kind": "web", "label": e["label"], "url": e["url"]})
    out = [{"kind": "doc", "file": f, "pages": sorted(p)} for f, p in docs.items()]
    return out + web


def run_turn(session, question: str, api_key: str, use_docs=True, use_web=True):
    """Generator: yields ('status', text) then ('final', markdown, sources)."""
    llm = make_llm(api_key)
    start = len(session["evidence"])  # evidence before this question
    agent = create_agent(llm, build_tools(session, use_docs, use_web), system_prompt=SYSTEM)
    messages = list(session["history"][-HISTORY_TURNS * 2:]) + [HumanMessage(content=question)]
    where = "documents" if (use_docs and session["files"]) or not use_web else "the web"
    yield ("status", f"Searching {where}…")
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
    final = verify(llm, last, session["evidence"], start)
    if len(session["evidence"]) == start and len(final) > 200:
        final += "\n\n*Note: no documents or web sources were used for this answer.*"
    session["history"] += [HumanMessage(content=question), AIMessage(content=final)]
    yield ("final", final, group_sources(final, session["evidence"], start))