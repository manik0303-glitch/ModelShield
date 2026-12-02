"""Backend role-based authorization with HMAC-signed authority tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional


class Role(str, Enum):
    VIEWER = "VIEWER"
    OPERATOR = "OPERATOR"
    SECURITY_OFFICER = "SECURITY_OFFICER"
    CI_SERVICE = "CI_SERVICE"
    ADMIN = "ADMIN"


PRIVILEGED_PASSPORT_ROLES = frozenset({Role.SECURITY_OFFICER.value, Role.ADMIN.value, Role.CI_SERVICE.value})
PRIVILEGED_GOVERNANCE_ROLES = frozenset({Role.SECURITY_OFFICER.value, Role.ADMIN.value})
OPERATOR_ROLES = frozenset({Role.OPERATOR.value, Role.SECURITY_OFFICER.value, Role.ADMIN.value, Role.CI_SERVICE.value})


class AuthorizationError(PermissionError):
    """Raised when a caller lacks verified backend authority for a security operation."""


@dataclass(frozen=True)
class AuthorityPrincipal:
    subject: str
    role: str
    issued_at: int
    expires_at: int

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "role": self.role,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
        }


class AuthorityManager:
    """Issues and verifies HMAC-SHA256 signed backend authority tokens."""

    def __init__(self, secret_key: bytes) -> None:
        self._secret_key = secret_key

    def issue_token(
        self,
        *,
        subject: str,
        role: Role | str,
        ttl_seconds: int = 28800,
    ) -> str:
        role_val = role.value if isinstance(role, Role) else str(role).upper()
        if role_val not in {r.value for r in Role}:
            raise ValueError(f"Unsupported role: {role!r}")
        if not subject.strip():
            raise ValueError("Authority subject cannot be empty.")
        now = int(time.time())
        payload = {
            "sub": subject.strip(),
            "role": role_val,
            "iat": now,
            "exp": now + int(ttl_seconds),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii")
        sig = hmac.new(self._secret_key, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_token(
        self,
        token: str,
        *,
        required_roles: Optional[Iterable[str]] = None,
    ) -> AuthorityPrincipal:
        if not token or "." not in token:
            raise AuthorizationError("Invalid or missing backend authorization token.")
        b64, sig = token.split(".", 1)
        expected_sig = hmac.new(self._secret_key, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, sig):
            raise AuthorizationError("Authorization token signature mismatch.")
        try:
            payload = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        except Exception as exc:
            raise AuthorizationError(f"Malformed authorization token payload: {exc}") from exc

        now = int(time.time())
        if int(payload.get("exp", 0)) <= now:
            raise AuthorizationError("Authorization token has expired.")

        role_val = str(payload.get("role", "")).upper()
        if required_roles is not None and role_val not in set(required_roles):
            raise AuthorizationError(
                f"Role '{role_val}' is not authorized for this operation; required: {sorted(set(required_roles))}."
            )

        return AuthorityPrincipal(
            subject=str(payload.get("sub", "unknown")),
            role=role_val,
            issued_at=int(payload.get("iat", 0)),
            expires_at=int(payload.get("exp", 0)),
        )
