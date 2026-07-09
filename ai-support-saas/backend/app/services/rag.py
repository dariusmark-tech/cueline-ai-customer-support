from typing import List, Tuple

from sqlalchemy.orm import Session

from app.core.config import settings, OFFLINE_MODE
from app.models.schema import DocumentChunk
from app.services.embeddings import embed, cosine_similarity


def retrieve(db: Session, query: str, tenant_id: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """Return the top_k most similar chunks (content, similarity) for a tenant.

    In production (Supabase/pgvector) this becomes a single SQL call to
    the match_chunks() function so the DB does the similarity search.
    Locally we do it in Python since SQLite has no vector index.
    """
    q_embedding = embed([query])[0]

    rows = db.query(DocumentChunk).filter(DocumentChunk.tenant_id == tenant_id).all()
    scored = [
        (row.content, cosine_similarity(q_embedding, row.embedding))
        for row in rows
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def generate_answer(business_name: str, question: str, context_chunks: List[str]) -> str:
    context = "\n\n".join(context_chunks)

    if OFFLINE_MODE or not context_chunks:
        if not context_chunks:
            return (
                f"I don't have any documents to answer that from yet for {business_name}. "
                "Please upload a document first, or I'll connect you to a human agent."
            )
        # Offline fallback: return the most relevant chunk directly so you
        # can see the retrieval pipeline working end-to-end without an API key.
        return (
            f"[OFFLINE MODE - no OpenAI key set] Based on the most relevant "
            f"document excerpt for {business_name}:\n\n{context_chunks[0][:400]}"
        )

    from openai import OpenAI
    client = OpenAI(api_key=settings.OPENAI_API_KEY)

    system_prompt = f"""You are a helpful customer support assistant for {business_name}.
Answer questions using only the provided context.
If the answer isn't in the context, say you'll connect them to a human agent.

Context:
{context}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_tokens=500,
        temperature=0.2,
    )
    return response.choices[0].message.content
