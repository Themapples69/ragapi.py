# ragapi.py
import os
from typing import Any, AsyncGenerator, Dict, List, Optional
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse, JSONResponse
import weaviate
from openai import AsyncOpenAI

WEAVIATE_URL = os.getenv("WEAVIATE_URL")
WEAVIATE_HOST = os.getenv("WEAVIATE_HOST")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
WEAVIATE_CLASS = os.getenv("WEAVIATE_CLASS", "DocumentChunk")  # <- default to your class
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

if not OPENAI_API_KEY or not WEAVIATE_API_KEY or not (WEAVIATE_URL or WEAVIATE_HOST):
    missing = [k for k, v in {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "WEAVIATE_API_KEY": WEAVIATE_API_KEY,
        "WEAVIATE_URL_or_HOST": WEAVIATE_URL or WEAVIATE_HOST
    }.items() if not v]
    raise RuntimeError(f"Missing required env vars: {', '.join(missing)}")

base_url = WEAVIATE_URL or f"https://{WEAVIATE_HOST}"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

wv = weaviate.Client(
    url=base_url,
    auth_client_secret=weaviate.AuthApiKey(WEAVIATE_API_KEY),
)
oai = AsyncOpenAI(api_key=OPENAI_API_KEY)

@app.get("/healthz")
def healthz():
    return PlainTextResponse("ok")

# ---- Retrieval tuned to DocumentChunk ----
DOC_FIELDS = [
    "documentId",
    "text",
    "pageStart",
    "pageEnd",
    "chunkIndex",
    "section",
    "sourceUri",
    "checksum",
    "_additional { score }",
]

def _try_hybrid(query: str, limit: int, where: Optional[Dict[str, Any]]):
    q = wv.query.get(WEAVIATE_CLASS, DOC_FIELDS).with_hybrid(query, alpha=0.75).with_limit(limit)
    if where: q = q.with_where(where)
    return q.do()

def _try_bm25(query: str, limit: int, where: Optional[Dict[str, Any]]):
    # Search across the most useful text fields
    q = wv.query.get(WEAVIATE_CLASS, DOC_FIELDS).with_bm25(query=query, properties=["text","section","sourceUri"]).with_limit(limit)
    if where: q = q.with_where(where)
    return q.do()

def retrieve(query: str, limit: int = 6, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    # Prefer hybrid; if the server rejects it (no vector index), fall back to BM25
    try:
        res = _try_hybrid(query, limit, where)
    except Exception:
        res = _try_bm25(query, limit, where)
    return res["data"]["Get"].get(WEAVIATE_CLASS, [])

def build_messages(user_msg: str, hits: List[Dict[str, Any]]):
    def one(h: Dict[str, Any], i: int) -> str:
        pages = ""
        if h.get("pageStart") is not None or h.get("pageEnd") is not None:
            ps, pe = h.get("pageStart"), h.get("pageEnd")
            pages = f" (pp. {ps}-{pe})" if ps is not None and pe is not None else f" (p. {ps or pe})"
        section = f" [{h.get('section')}]" if h.get("section") else ""
        src = h.get("sourceUri") or "N/A"
        return f"#{i+1}{section}{pages}\n{h.get('text','')}\nSOURCE: {src}"

    ctx = "\n\n---\n\n".join(one(h, i) for i, h in enumerate(hits))
    return [
        {"role": "system",
         "content": "You are a concise, factual assistant. Use ONLY the provided context. If the answer is not present, say you don't know."},
        {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION:\n{user_msg}\n\nAnswer:"},
    ]

@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    user = str(body.get("message", "")).strip()
    if not user:
        return JSONResponse({"error": "message required"}, status_code=400)

    topk = int(body.get("topK", 6))
    where = body.get("where")

    hits = retrieve(user, topk, where)
    messages = build_messages(user, hits)

    async def event_stream() -> AsyncGenerator[bytes, None]:
        try:
            stream = await oai.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    yield f"data: { {'delta': delta} }\n\n".encode("utf-8")
            # return citations matching your schema
            sources = [
                {
                    "documentId": h.get("documentId"),
                    "section": h.get("section"),
                    "sourceUri": h.get("sourceUri"),
                    "pageStart": h.get("pageStart"),
                    "pageEnd": h.get("pageEnd"),
                    "chunkIndex": h.get("chunkIndex"),
                    "score": h.get("_additional", {}).get("score"),
                } for h in hits
            ]
            yield f"data: { {'meta': {'sources': sources}, 'done': True} }\n\n".encode("utf-8")
        except Exception as e:
            yield f"data: { {'error': 'inference_failed', 'detail': str(e)} }\n\n".encode("utf-8")

    return StreamingResponse(event_stream(), media_type="text/event-stream")

