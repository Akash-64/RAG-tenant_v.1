from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.rbac import Permission, Principal, Role
from app.core.db import get_session
from app.core.logging_setup import bind
from app.core.errors import ForbiddenError, UnauthorizedError
from app.core.tenancy import set_tenant_context
from app.core.tokens import decode_access_token
from app.models import Membership, User

_bearer = HTTPBearer(auto_error=False)  # we raise our own 401 so the error shape matches the rest of the API


async def get_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    session: AsyncSession = Depends(get_session),
) -> Principal:
    """
    Token -> Principal, with the DATABASE as the source of truth:
      * the user must still exist and be active (deactivation is immediate);
      * the user must hold a Membership in the token's selected org (`tid`);
      * the role is read from that Membership, not the token (role changes are immediate).
    Then the session is bound to that tenant for application filters AND
    for Postgres row-level security (core/tenancy.py).
    """
    if credentials is None:
        raise UnauthorizedError("Authentication required")
    claims = decode_access_token(credentials.credentials)
    try:
        user_id = int(claims["sub"])
        tenant_id = int(claims["tid"])
    except (TypeError, ValueError):
        raise UnauthorizedError("Invalid or expired token") from None

    row = (await session.execute(
        select(User, Membership)
        .join(Membership, Membership.user_id == User.id)
        .where(User.id == user_id, Membership.tenant_id == tenant_id)
    )).first()
    if row is None:
        raise UnauthorizedError("Invalid or expired token")
    user, membership = row
    if not user.is_active:
        raise UnauthorizedError("Invalid or expired token")  # one message: don't reveal which check failed

    await set_tenant_context(session, membership.tenant_id)
    bind(tenant_id=membership.tenant_id, user_id=user.id)
    return Principal(
        user_id=user.id,
        tenant_id=membership.tenant_id,
        role=Role(membership.role),
        email=user.email,
    )


def require(permission: Permission):
    """Dependency factory: `principal = Depends(require(Permission.X))`."""

    async def _check(principal: Principal = Depends(get_principal)) -> Principal:
        if not principal.can(permission):
            raise ForbiddenError(
                "Your role does not permit this action", details={"required": permission.value}
            )
        return principal

    return _check
