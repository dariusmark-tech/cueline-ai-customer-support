from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.schema import Tenant

router = APIRouter(prefix="/tenants", tags=["tenants"])


class CreateTenantRequest(BaseModel):
    name: str


@router.post("")
def create_tenant(req: CreateTenantRequest, db: Session = Depends(get_db)):
    """Create a business account. In production this happens automatically
    on Supabase Auth signup; locally we expose it directly so you can test."""
    tenant = Tenant(name=req.name)
    db.add(tenant)
    db.commit()
    db.refresh(tenant)
    return {
        "tenant_id": tenant.id,
        "name": tenant.name,
        "widget_key": tenant.widget_key,
        "plan": tenant.plan,
    }


@router.get("")
def list_tenants(db: Session = Depends(get_db)):
    tenants = db.query(Tenant).all()
    return [
        {"tenant_id": t.id, "name": t.name, "widget_key": t.widget_key, "plan": t.plan}
        for t in tenants
    ]
