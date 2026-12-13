from datetime import datetime, timedelta, timezone

import pytest

from oauth_pkce_store import OAuthPKCEStateError, OAuthPKCEStateStore


class MemoryRepository:
    def __init__(self):
        self.rows = {}

    def insert(self, state, code_verifier, created_at):
        self.rows[state] = {
            "state": state,
            "code_verifier": code_verifier,
            "created_at": created_at,
        }

    def delete_expired(self, cutoff):
        cutoff_dt = datetime.fromisoformat(cutoff)
        self.rows = {
            state: row for state, row in self.rows.items()
            if datetime.fromisoformat(row["created_at"]) >= cutoff_dt
        }

    def delete_and_return(self, state):
        return self.rows.pop(state, None)


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 13, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


STATE = "s" * 43
VERIFIER = "v" * 64


def test_create_and_consume_once():
    repository = MemoryRepository()
    store = OAuthPKCEStateStore(repository)

    store.create(STATE, VERIFIER)

    assert store.consume(STATE) == VERIFIER
    with pytest.raises(OAuthPKCEStateError):
        store.consume(STATE)


def test_expired_state_is_rejected_and_cleaned():
    repository = MemoryRepository()
    clock = Clock()
    store = OAuthPKCEStateStore(repository, clock=clock)
    store.create(STATE, VERIFIER)
    clock.now += timedelta(minutes=11)

    with pytest.raises(OAuthPKCEStateError):
        store.consume(STATE)
    assert STATE not in repository.rows


def test_unknown_state_is_rejected():
    store = OAuthPKCEStateStore(MemoryRepository())

    with pytest.raises(OAuthPKCEStateError):
        store.consume(STATE)


def test_invalid_state_is_rejected():
    store = OAuthPKCEStateStore(MemoryRepository())

    with pytest.raises(OAuthPKCEStateError):
        store.create("not-a-valid-state", VERIFIER)
