from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.schema import Tenant, Conversation, Message
from app.services.rag import retrieve, generate_answer

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    widget_key: str
    session_id: str
    message: str


@router.post("/chat")
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    # 1. Resolve tenant from the public widget key (no JWT needed --
    #    this is the endpoint the embeddable widget calls directly)
    tenant = db.query(Tenant).filter(Tenant.widget_key == req.widget_key).first()
    if not tenant:
        raise HTTPException(404, "Widget not found")

    # 2. Retrieve top matching chunks
    results = retrieve(db, req.message, tenant.id, top_k=5)
    context_chunks = [content for content, score in results if score > 0]

    # 3 & 4. Build prompt + generate grounded answer
    answer = generate_answer(tenant.name, req.message, context_chunks)

    # 5. Persist conversation + messages
    conversation = (
        db.query(Conversation)
        .filter(Conversation.tenant_id == tenant.id, Conversation.session_id == req.session_id)
        .first()
    )
    if not conversation:
        conversation = Conversation(tenant_id=tenant.id, session_id=req.session_id)
        db.add(conversation)
        db.commit()
        db.refresh(conversation)

    db.add(Message(conversation_id=conversation.id, role="user", content=req.message))
    db.add(Message(conversation_id=conversation.id, role="assistant", content=answer))
    db.commit()

    return {
        "reply": answer,
        "session_id": req.session_id,
        "sources_used": len(context_chunks),
    }
