from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.database import Base, engine
from app.core.config import OFFLINE_MODE
from app.api import tenants, documents, chat

Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI Customer Support SaaS", version="0.1.0")

# CORS: wide-open here for local dev. In Phase 4 (production) restrict
# allow_origins to your real frontend domain only.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tenants.router)
app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health")
def health_check():
    return {"status": "ok", "mode": "offline (no OpenAI key)" if OFFLINE_MODE else "live (OpenAI connected)"}
