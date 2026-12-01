"""Security-hardening regression tests (S1, S2, S4, S5, S10)."""

import pytest
from fastapi.testclient import TestClient

import config


# ── S1: admin key comparison is timing-safe ─────────────────────────────────


def test_admin_key_compare_rejects_wrong_key(monkeypatch):
    monkeypatch.setattr(config.settings, "ADMIN_API_KEY", "known-good-key-xyz")
    from api import _admin_key_matches

    assert _admin_key_matches("wrong-key") is False
    assert _admin_key_matches("") is False
    assert _admin_key_matches(None) is False


def test_admin_key_compare_accepts_correct_key(monkeypatch):
    monkeypatch.setattr(config.settings, "ADMIN_API_KEY", "known-good-key-xyz")
    from api import _admin_key_matches

    assert _admin_key_matches("known-good-key-xyz") is True


def test_admin_key_compare_handles_length_mismatch(monkeypatch):
    """A short attacker guess must not short-circuit the compare."""
    monkeypatch.setattr(
        config.settings, "ADMIN_API_KEY", "a-fairly-long-admin-api-key-123"
    )
    from api import _admin_key_matches

    assert _admin_key_matches("a") is False
    assert _admin_key_matches("a" * 1000) is False


# ── S2: refuse to boot in production with the placeholder key ───────────────


def test_default_admin_key_raises_in_production(monkeypatch):
    monkeypatch.setattr(config.settings, "APP_ENV", "production")
    monkeypatch.setattr(
        config.settings, "ADMIN_API_KEY", "change-this-in-production"
    )
    from api import _refuse_default_admin_key_in_prod

    with pytest.raises(RuntimeError, match="placeholder"):
        _refuse_default_admin_key_in_prod()


def test_default_admin_key_ok_outside_production(monkeypatch):
    monkeypatch.setattr(config.settings, "APP_ENV", "development")
    monkeypatch.setattr(
        config.settings, "ADMIN_API_KEY", "change-this-in-production"
    )
    from api import _refuse_default_admin_key_in_prod

    # must not raise
    _refuse_default_admin_key_in_prod()


def test_non_default_admin_key_ok_in_production(monkeypatch):
    monkeypatch.setattr(config.settings, "APP_ENV", "production")
    monkeypatch.setattr(config.settings, "ADMIN_API_KEY", "a-real-secret-value")
    from api import _refuse_default_admin_key_in_prod

    _refuse_default_admin_key_in_prod()


# ── S5 + S10: live response headers via TestClient ──────────────────────────


@pytest.fixture
def client():
    from api import app

    with TestClient(app) as c:
        yield c


def test_security_headers_present_on_responses(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert r.headers.get("Referrer-Policy") == "no-referrer"
    assert "Permissions-Policy" in r.headers


def test_delete_requires_admin_key(client):
    r = client.delete("/api/v1/history/1")
    assert r.status_code == 403


def test_delete_rejects_wrong_admin_key(client):
    r = client.delete(
        "/api/v1/history/1", headers={"X-Admin-Key": "definitely-wrong"}
    )
    assert r.status_code == 403
