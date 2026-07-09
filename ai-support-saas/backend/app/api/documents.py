import os
import uuid

from fastapi import APIRouter, UploadFile, HTTPException, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.schema import DocumentModel, DocumentChunk
from app.services.document_processor import extract_text, chunk_text
from app.services.embeddings import embed

router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")
UPLOAD_DIR = "data/uploads"
MAX_FILE_SIZE_MB = 10


@router.post("/upload")
async def upload_document(
    tenant_id: str,
    file: UploadFile,
    db: Session = Depends(get_db),
):
    # 1. Validate file type by extension (production also checks MIME
    #    server-side with python-magic -- see Section 5.2 of the guide)
    if not file.filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(400, "Only PDF, DOCX, or TXT files allowed")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"File exceeds {MAX_FILE_SIZE_MB}MB limit")

    # 2. Save file to local storage (Supabase Storage in production)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    storage_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{file.filename}")
    with open(storage_path, "wb") as f:
        f.write(content)

    # 3. Create DB record
    doc = DocumentModel(
        tenant_id=tenant_id,
        filename=file.filename,
        storage_path=storage_path,
        status="processing",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # 4. Process synchronously for local dev (Celery background job in
    #    production -- see Phase 2 of the guide for the async version)
    try:
        text = extract_text(content, file.filename)
        chunks = chunk_text(text)
        if not chunks:
            doc.status = "failed"
            db.commit()
            raise HTTPException(400, "No extractable text found in file")

        vectors = embed(chunks)
        for chunk_content, vector in zip(chunks, vectors):
            db.add(DocumentChunk(
                tenant_id=tenant_id,
                document_id=doc.id,
                content=chunk_content,
                embedding=vector,
                chunk_metadata={"filename": file.filename},
            ))
        doc.status = "ready"
        db.commit()
    except Exception as e:
        doc.status = "failed"
        db.commit()
        raise HTTPException(500, f"Processing failed: {e}")

    return {"document_id": doc.id, "status": doc.status, "chunks_created": len(chunks)}


@router.get("")
def list_documents(tenant_id: str, db: Session = Depends(get_db)):
    docs = db.query(DocumentModel).filter(DocumentModel.tenant_id == tenant_id).all()
    return [
        {"document_id": d.id, "filename": d.filename, "status": d.status}
        for d in docs
    ]
