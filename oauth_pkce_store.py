"""Short-lived, single-use PKCE state storage backed by Supabase Postgres."""

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional


STATE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")
VERIFIER_PATTERN = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")


class OAuthPKCEStateError(ValueError):
    """Invalid, unknown, or expired OAuth state."""


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise OAuthPKCEStateError("OAuth state timestamp is invalid")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class OAuthPKCEStateStore:
    """Store OAuth PKCE pairs through a repository with atomic consume semantics."""

    def __init__(self, repository, ttl: timedelta = timedelta(minutes=10), clock=None):
        self.repository = repository
        self.ttl = ttl
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def _cleanup(self, now: datetime) -> None:
        self.repository.delete_expired((now - self.ttl).isoformat())

    def create(self, state: str, code_verifier: str) -> None:
        if not isinstance(state, str) or not STATE_PATTERN.fullmatch(state):
            raise OAuthPKCEStateError("OAuth state is invalid")
        if not isinstance(code_verifier, str) or not VERIFIER_PATTERN.fullmatch(code_verifier):
            raise OAuthPKCEStateError("PKCE verifier is invalid")

        now = self.clock().astimezone(timezone.utc)
        self._cleanup(now)
        self.repository.insert(state, code_verifier, now.isoformat())

    def consume(self, state: str) -> str:
        now = self.clock().astimezone(timezone.utc)
        self._cleanup(now)
        if not isinstance(state, str) or not STATE_PATTERN.fullmatch(state):
            raise OAuthPKCEStateError("OAuth state is invalid or expired")

        # Repository deletion returns the row in one database operation, making
        # state consumption atomic and single-use across app instances.
        row: Optional[dict] = self.repository.delete_and_return(state)
        if not row:
            raise OAuthPKCEStateError("OAuth state is missing or expired")

        created_at = _as_utc(row.get("created_at"))
        if now - created_at > self.ttl or created_at > now:
            raise OAuthPKCEStateError("OAuth state is missing or expired")
        code_verifier = row.get("code_verifier")
        if not isinstance(code_verifier, str) or not VERIFIER_PATTERN.fullmatch(code_verifier):
            raise OAuthPKCEStateError("PKCE verifier is invalid")
        return code_verifier


class SupabaseOAuthPKCERepository:
    """Minimal adapter for the service-role Supabase client."""

    def __init__(self, client):
        self.client = client

    def insert(self, state: str, code_verifier: str, created_at: str) -> None:
        self.client.table("oauth_pkce_states").insert({
            "state": state,
            "code_verifier": code_verifier,
            "created_at": created_at,
        }).execute()

    def delete_expired(self, cutoff: str) -> None:
        self.client.table("oauth_pkce_states").delete().lt("created_at", cutoff).execute()

    def delete_and_return(self, state: str) -> Optional[dict]:
        result = (
            self.client.table("oauth_pkce_states")
            .delete()
            .eq("state", state)
            .select("state,code_verifier,created_at")
            .execute()
        )
        return result.data[0] if result.data else None
