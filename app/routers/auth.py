from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import get_principal
from app.auth.rbac import Principal
from app.core.db import get_session
from app.schemas import (
    LoginRequest, OrgMembershipRead, RegisterRequest, SelectOrgRequest, TokenResponse, UserRead,
)
from app.services import auth_service

router = APIRouter(tags=["auth"])


@router.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(payload: RegisterRequest, session: AsyncSession = Depends(get_session)):
    """Create a tenant and its first user (the OWNER). Returns a token so the
    caller is logged in immediately."""
    tenant, user, token = await auth_service.register_tenant(
        session, payload.tenant_name, payload.email, payload.password
    )
    return TokenResponse(access_token=token, tenant_id=tenant.id, tenant_slug=tenant.slug, role=user.role)


@router.post("/auth/login", response_model=TokenResponse)
async def login(payload: LoginRequest, session: AsyncSession = Depends(get_session)):
    _user, membership, token = await auth_service.authenticate(session, payload.email, payload.password)
    return TokenResponse(access_token=token, tenant_id=membership.tenant_id, role=membership.role)


@router.get("/auth/orgs", response_model=list[OrgMembershipRead])
async def list_orgs(
    principal: Principal = Depends(get_principal),
    session: AsyncSession = Depends(get_session),
):
    """List organizations the signed-in user belongs to (never another user's)."""
    rows = await auth_service.list_user_orgs(session, principal)
    return [
        OrgMembershipRead(
            tenant_id=tenant.id,
            tenant_name=tenant.name,
            tenant_slug=tenant.slug,
            role=membership.role,
            is_current=tenant.id == principal.tenant_id,
        )
        for membership, tenant in rows
    ]


@router.post("/auth/select-org", response_model=TokenResponse)
async def select_org(
    payload: SelectOrgRequest,
    principal: Principal = Depends(get_principal),
    session: AsyncSession = Depends(get_session),
):
    """Verify membership in `payload.tenant_id` and issue a token scoped to that org."""
    tenant, membership, token = await auth_service.select_org(session, principal, payload.tenant_id)
    return TokenResponse(
        access_token=token,
        tenant_id=tenant.id,
        tenant_slug=tenant.slug,
        role=membership.role,
    )


@router.get("/me", response_model=UserRead)
async def me(principal: Principal = Depends(get_principal), session: AsyncSession = Depends(get_session)):
    from app.models import User  # local: avoid a router-level import cycle with models in type hints
    user = await session.get(User, principal.user_id)
    return UserRead(
        id=user.id,
        tenant_id=principal.tenant_id,
        email=user.email,
        role=principal.role.value,
        is_active=user.is_active,
        created_at=user.created_at,
    )
