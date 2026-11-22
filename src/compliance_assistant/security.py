"""JWT authentication. The `tenant_id` claim scopes every policy query and job."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from compliance_assistant.config import Settings
from compliance_assistant.container import get_container

Role = Literal["analyst", "viewer"]
_bearer = HTTPBearer(auto_error=False)


class Principal(BaseModel):
    user: str
    tenant_id: str
    role: Role


def issue_token(settings: Settings, *, user: str, tenant_id: str, role: Role) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": user,
        "tenant_id": tenant_id,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_ttl_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(settings: Settings, token: str) -> Principal:
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        return Principal(user=claims["sub"], tenant_id=claims["tenant_id"], role=claims["role"])
    except (jwt.PyJWTError, KeyError) as err:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Invalid token: {err}") from err


def current_principal(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Principal:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    return decode_token(get_container().settings, creds.credentials)


def require_analyst(p: Principal = Depends(current_principal)) -> Principal:
    if p.role != "analyst":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Analyst role required")
    return p
