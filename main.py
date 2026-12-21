import asyncio, json, os, re, shutil, tempfile, threading, time
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import library
from agent import friendly_error, run_turn
from config import MAX_FILES, MODEL

MAX_BYTES = 20 * 1024 * 1024
MAX_QUESTIONS = 40
DIRS: dict[str, str] = {}

app = FastAPI(title="ResearchPilot")


@app.middleware("http")
async def headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "no-referrer"
    return r


def sess(sid: str):
    s = library.get_session(sid or "")
    if not s:
        raise HTTPException(404, "Session expired. Refresh the page.")
    return s


def safe_name(n: str) -> str:
    n = os.path.basename(n or "file.pdf")
    n = re.sub(r"[^A-Za-z0-9._ -]", "_", n)[:80]
    return n if n.lower().endswith(".pdf") else n + ".pdf"


def janitor():
    while True:
        time.sleep(300)
        for sid in list(library.purge()):
            d = DIRS.pop(sid, None)
            if d:
                shutil.rmtree(d, ignore_errors=True)


@app.on_event("startup")
def startup():
    threading.Thread(target=janitor, daemon=True).start()
    threading.Thread(target=library.embeddings, daemon=True).start()


@app.post("/api/session")
def create_session():
    return {"session_id": library.new_session(), "model": MODEL, "max_files": MAX_FILES}


def lib_payload(s):
    return {"files": list(s["files"].keys()), "max_files": MAX_FILES}


@app.get("/api/library")
def get_library(x_session_id: str = Header("")):
    return lib_payload(sess(x_session_id))


@app.post("/api/library")
async def upload(files: list[UploadFile] = File(...), x_session_id: str = Header("")):
    s = sess(x_session_id)
    folder = DIRS.setdefault(x_session_id, tempfile.mkdtemp(prefix="rp_"))
    for f in files[:MAX_FILES]:
        data = await f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than 20 MB.")
        if not data.startswith(b"%PDF-"):
            raise HTTPException(400, f"{f.filename} is not a PDF.")
        name = safe_name(f.filename)
        path = os.path.join(folder, name)
        with open(path, "wb") as out:
            out.write(data)
        try:
            with s["lock"]:
                await run_in_threadpool(library.add_pdf, s, name, path)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception:
            raise HTTPException(400, f"Could not read {name}.")
    return lib_payload(s)


@app.delete("/api/library/{name}")
def delete_file(name: str, x_session_id: str = Header("")):
    s = sess(x_session_id)
    with s["lock"]:
        library.remove_file(s, name)
    return lib_payload(s)


def sse(event: str, payload) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.post("/api/chat")
async def chat(request: Request, x_session_id: str = Header(""), x_gemini_key: str = Header("")):
    s = sess(x_session_id)
    if not x_gemini_key.strip():
        raise HTTPException(400, "Gemini API key required.")
    body = await request.json()
    q = str(body.get("message", "")).strip()[:2000]
    if not q:
        raise HTTPException(400, "Empty message.")
    if s["questions"] >= MAX_QUESTIONS:
        raise HTTPException(429, "Question limit reached for this session. Start a new chat.")
    if not s["lock"].acquire(blocking=False):
        raise HTTPException(409, "Another request is still running.")
    s["questions"] += 1

    async def stream():
        gen = run_turn(s, q, x_gemini_key.strip())
        try:
            while True:
                item = await run_in_threadpool(next, gen, None)
                if item is None:
                    break
                if item[0] == "status":
                    yield sse("status", {"text": item[1]})
                else:
                    yield sse("final", {"markdown": item[1], "sources": item[2]})
        except Exception as e:
            print("[turn] error:", repr(e)[:300])
            yield sse("error", {"message": friendly_error(e)})
        finally:
            s["lock"].release()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/chat")
def reset(x_session_id: str = Header("")):
    s = sess(x_session_id)
    s["history"], s["evidence"], s["questions"] = [], [], 0
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
