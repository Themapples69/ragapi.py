# app/main.py
import os
from typing import Any, AsyncGenerator, Dict, List, Optional
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse, JSONResponse
import weaviate
from openai import AsyncOpenAI

# --- env (accept URL or host) ---
WEAVIATE_URL = os.getenv("WEAVIATE_URL")           # e.g. https://xxx.weaviate.cloud
WEAVIATE_HOST = os.getenv("WEAVIATE_HOST")         # e.g. xxx.weaviate.cloud (optional)
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
WEAVIATE_CLASS = os.getenv("WEAVIATE_CLASS", os.getenv("BOXING_COLLECTION", "Document"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

if not OPENAI_API_KEY or not WEAVIATE_API_KEY or not (WEAVIATE_URL or WEAVIATE_HOST):
    missing = [k for k, v in {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "WEAVIATE_API_KEY": WEAVIATE_API_KEY,
        "WEAVIATE_URL_or_HOST": WEAVIATE_URL or WEAVIATE_HOST
    }.items() if not v]
    raise RuntimeError(f"Missing required env vars: {', '.join(missing)}")

# Build the URL if only host is provided
base_url = WEAVIATE_URL or f"https://{WEAVIATE_HOST}"

# --- app ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten for prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- clients ---
wv = weaviate.Client(
    url=base_url,
    auth_client_secret=weaviate.AuthApiKey(WEAVIATE_API_KEY),
)

oai = AsyncOpenAI(api_key=OPENAI_API_KEY)

@app.get("/healthz")
def healthz():
    return PlainTextResponse("ok")

def retrieve(query: str, limit: int = 6, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    q = (
        wv.query
        .get(
            WEAVIATE_CLASS,
            ["id", "text", "title", "url", "section", "docId", "_additional { score }"],
        )
        .with_hybrid(query, alpha=0.75)
        .with_limit(limit)
    )
    if where:
        q = q.with_where(where)
    res = q.do()
    return res["data"]["Get"].get(WEAVIATE_CLASS, [])

def build_messages(user_msg: str, hits: List[Dict[str, Any]]):
    ctx = "\n\n---\n\n".join(
        f"#{i+1} {h.get('title','')}\n{h.get('text','')}\nSOURCE: {h.get('url','N/A')}"
        for i, h in enumerate(hits)
    )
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
            sources = [
                {"title": h.get("title"), "url": h.get("url"),
                 "score": h.get("_additional", {}).get("score"),
                 "docId": h.get("docId"), "section": h.get("section")}
                for h in hits
            ]
            yield f"data: { {'meta': {'sources': sources}, 'done': True} }\n\n".encode("utf-8")
        except Exception as e:
            yield f"data: { {'error': 'inference_failed', 'detail': str(e)} }\n\n".encode("utf-8")

    return StreamingResponse(event_stream(), media_type="text/event-stream")
