import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from config import MODEL, MAX_FILES
from library import SESSIONS, embeddings, get_session, purge, sync_library
from agent import run_turn, friendly_error

app = FastAPI(title="ResearchPilot API", docs_url="/api/docs", redoc_url=None)

SID_RE = re.compile(r"^[a-f0-9]{32}$")
MAX_UPLOAD = 20 * 1024 * 1024      # bytes per PDF
MAX_QUESTIONS = 40                 # per session, protects your Tavily quota
DIRS: dict[str, str] = {}          # session id -> temp folder holding its PDFs
STATIC = Path(__file__).parent / "static"

# Warm up the embedding model, and clean up expired sessions' files.
threading.Thread(target=embeddings, daemon=True).start()


def _janitor():
    while True:
        time.sleep(600)
        purge()
        for sid in [k for k in DIRS if k not in SESSIONS]:
            shutil.rmtree(DIRS.pop(sid), ignore_errors=True)


threading.Thread(target=_janitor, daemon=True).start()


@app.middleware("http")
async def security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


# ---------- helpers ----------

def require_session(sid: str | None) -> dict:
    if not sid or not SID_RE.match(sid) or sid not in SESSIONS:
        raise HTTPException(401, "Session expired. Reload the page.")
    s = get_session(sid)
    s.setdefault("lock", threading.Lock())
    s.setdefault("paths", [])
    s.setdefault("questions", 0)
    return s


def session_dir(sid: str) -> str:
    d = DIRS.get(sid)
    if not d or not os.path.isdir(d):
        d = tempfile.mkdtemp(prefix="rp_")
        DIRS[sid] = d
    return d


def safe_name(name: str | None) -> str:
    base = os.path.basename((name or "document.pdf").replace("\\", "/"))
    base = re.sub(r"[^\w.\- ()]", "_", base).strip(" .") or "document.pdf"
    return base[:80]


def library_state(s: dict) -> dict:
    return {"uploaded": [os.path.basename(p) for p in s["paths"]],
            "files": s["files"], "passages": s["passages"], "notes": s["notes"]}


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------- routes ----------

@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL,
            "web_search": bool(os.environ.get("TAVILY_API_KEY"))}


@app.post("/api/session")
def create_session():
    sid = uuid.uuid4().hex
    get_session(sid)
    return {"session_id": sid, "model": MODEL, "max_files": MAX_FILES}


@app.get("/api/library")
def get_library(x_session_id: str | None = Header(None)):
    return library_state(require_session(x_session_id))


@app.post("/api/library")
async def add_files(files: list[UploadFile] = File(...),
                    x_session_id: str | None = Header(None)):
    s = require_session(x_session_id)
    names = {os.path.basename(p) for p in s["paths"]} | {safe_name(f.filename) for f in files}
    if len(names) > MAX_FILES:
        raise HTTPException(400, f"At most {MAX_FILES} PDFs per session.")

    folder = session_dir(x_session_id)
    for f in files:
        name = safe_name(f.filename)
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"{name}: only PDF files are accepted.")
        target = os.path.join(folder, name)
        size, too_big = 0, False
        with open(target, "wb") as out:
            while True:
                chunk = await f.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD:
                    too_big = True
                    break
                out.write(chunk)
        if too_big:
            os.remove(target)
            raise HTTPException(413, f"{name} is larger than {MAX_UPLOAD // (1024 * 1024)} MB.")
        with open(target, "rb") as fh:
            if fh.read(5) != b"%PDF-":
                os.remove(target)
                raise HTTPException(400, f"{name} is not a valid PDF.")
        if target not in s["paths"]:
            s["paths"].append(target)

    await run_in_threadpool(sync_library, x_session_id, list(s["paths"]))
    return library_state(s)


@app.delete("/api/library/{name}")
async def remove_file(name: str, x_session_id: str | None = Header(None)):
    s = require_session(x_session_id)
    keep = []
    for p in s["paths"]:
        if os.path.basename(p) == name:
            try:
                os.remove(p)
            except OSError:
                pass
        else:
            keep.append(p)
    s["paths"] = keep
    await run_in_threadpool(sync_library, x_session_id, list(keep))
    return library_state(s)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@app.post("/api/chat")
def chat(body: ChatIn,
         x_session_id: str | None = Header(None),
         x_gemini_key: str | None = Header(None)):
    s = require_session(x_session_id)
    key = (x_gemini_key or "").strip()
    if not key:
        raise HTTPException(400, "Add your Gemini API key first.")
    if s["questions"] >= MAX_QUESTIONS:
        raise HTTPException(429, "Question limit reached for this session. Reload the page to start a new one.")
    if not s["lock"].acquire(blocking=False):
        raise HTTPException(409, "Still answering the previous question.")
    s["questions"] += 1
    question = body.message.strip()

    def stream():
        try:
            for ev in run_turn(s, question, key):
                if ev[0] == "status":
                    yield sse("status", {"text": ev[1]})
                else:
                    yield sse("final", {"answer": ev[1],
                                        "sources": ev[2] if len(ev) > 2 else []})
        except Exception as e:
            traceback.print_exc()
            yield sse("error", {"message": friendly_error(e)})
        finally:
            s["lock"].release()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/chat")
def reset_chat(x_session_id: str | None = Header(None)):
    s = require_session(x_session_id)
    s["history"], s["evidence"] = [], []
    return {"ok": True}


# ---------- front end ----------

app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")