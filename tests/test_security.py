"""Tests for backend/security.py and how main.py wires it in."""

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from backend import security
from backend.config import Settings, settings
from backend.security import (
    _hostname_from_host_header,
    is_loopback_address,
    require_api_access,
    validate_startup_config,
)


# --- helpers -----------------------------------------------------------------

@pytest.fixture
def guarded_app():
    """Tiny app using the real dependency, so these tests don't import main.py."""
    app = FastAPI(dependencies=[Depends(require_api_access)])

    @app.get("/api/data")
    def data():
        return {"secret": 1}

    @app.get("/api/auth")
    def auth():
        return {"ok": True}

    @app.get("/")
    def index():
        return {"page": True}

    return app


@pytest.fixture
def as_loopback_client(monkeypatch):
    """Starlette's TestClient connects as 'testclient'; pretend to be 127.0.0.1."""
    monkeypatch.setattr(security, "_client_host", lambda request: "127.0.0.1")


# --- address / header parsing ------------------------------------------------

@pytest.mark.parametrize(
    "addr",
    ["127.0.0.1", "127.5.5.5", "::1", "[::1]", "localhost", "LOCALHOST", "::ffff:127.0.0.1"],
)
def test_loopback_addresses(addr):
    assert is_loopback_address(addr)


@pytest.mark.parametrize(
    "addr",
    ["0.0.0.0", "192.168.1.5", "10.0.0.2", "8.8.8.8", "evil.com", "localhost.evil.com",
     "127.0.0.1.evil.com", "::", "::ffff:10.0.0.1", "", None, "testclient"],
)
def test_non_loopback_addresses(addr):
    assert not is_loopback_address(addr)


@pytest.mark.parametrize(
    "header, expected",
    [
        ("localhost:8000", "localhost"),
        ("127.0.0.1:8000", "127.0.0.1"),
        ("[::1]:8000", "::1"),
        ("LocalHost", "localhost"),
        ("evil.com:8000", "evil.com"),
        ("localhost@evil.com", "evil.com"),  # userinfo trick: real host is evil.com
        ("", None),
        (None, None),
    ],
)
def test_hostname_from_host_header(header, expected):
    assert _hostname_from_host_header(header) == expected


# --- token mode --------------------------------------------------------------

def test_token_mode_rejects_missing_and_wrong_tokens(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    c = TestClient(guarded_app)
    for headers in (
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer "},
        {"Authorization": "s3cret-token"},  # no scheme
        {"Authorization": "Basic s3cret-token"},  # wrong scheme
        {"Authorization": "Bearer s3cret-token-extra"},
        {"Authorization": "Bearer s3cret-toke"},
    ):
        r = c.get("/api/data", headers=headers)
        assert r.status_code == 401, headers
        assert r.headers["www-authenticate"] == "Bearer"
        assert "secret" not in r.text


def test_token_mode_accepts_correct_token_from_any_client(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    # TestClient is a non-loopback client with a non-localhost Host header;
    # with a valid token that must still be allowed (that's the remote-use case).
    r = TestClient(guarded_app).get(
        "/api/data", headers={"Authorization": "Bearer s3cret-token"}
    )
    assert r.status_code == 200 and r.json() == {"secret": 1}


def test_token_comparison_handles_non_ascii_without_crashing(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    r = TestClient(guarded_app).get(
        "/api/data", headers={"Authorization": "Bearer ünïcode".encode("utf-8")}
    )
    assert r.status_code == 401


def test_page_and_auth_info_are_public_even_with_token(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    c = TestClient(guarded_app)
    assert c.get("/").status_code == 200
    assert c.get("/api/auth").status_code == 200


# --- no-token (localhost-only) mode -------------------------------------------

def test_no_token_rejects_remote_clients(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "")
    r = TestClient(guarded_app).get("/api/data", headers={"Host": "localhost:8000"})
    assert r.status_code == 403
    assert "API_TOKEN" in r.json()["detail"]


def test_no_token_allows_loopback_client_with_localhost_host(
    guarded_app, monkeypatch, as_loopback_client
):
    monkeypatch.setattr(settings, "api_token", "")
    c = TestClient(guarded_app)
    for host in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000", "localhost"):
        assert c.get("/api/data", headers={"Host": host}).status_code == 200, host


def test_no_token_blocks_dns_rebinding(guarded_app, monkeypatch, as_loopback_client):
    """Attacker domain resolves to 127.0.0.1: the client IP is loopback, but the
    Host header is the attacker's domain."""
    monkeypatch.setattr(settings, "api_token", "")
    c = TestClient(guarded_app)
    for host in ("evil.com", "evil.com:8000", "localhost.evil.com", "127.0.0.1.evil.com"):
        r = c.get("/api/data", headers={"Host": host})
        assert r.status_code == 403, host


def test_no_token_public_paths_still_open(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "")
    c = TestClient(guarded_app)  # remote client, but these paths are public
    assert c.get("/").status_code == 200
    assert c.get("/api/auth").status_code == 200


def test_whitespace_only_token_counts_as_unset(guarded_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "   ")
    r = TestClient(guarded_app).get("/api/data", headers={"Authorization": "Bearer "})
    assert r.status_code == 403  # localhost-only mode, not "token mode with a blank token"


# --- startup validation --------------------------------------------------------

@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_startup_ok_on_loopback_without_token(monkeypatch, host):
    monkeypatch.setattr(settings, "host", host)
    monkeypatch.setattr(settings, "api_token", "")
    validate_startup_config()


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::"])
def test_startup_refuses_exposed_host_without_token(monkeypatch, host):
    monkeypatch.setattr(settings, "host", host)
    monkeypatch.setattr(settings, "api_token", "")
    with pytest.raises(RuntimeError, match="API_TOKEN"):
        validate_startup_config()


def test_startup_allows_exposed_host_with_token(monkeypatch):
    monkeypatch.setattr(settings, "host", "0.0.0.0")
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    validate_startup_config()


# --- settings defaults ---------------------------------------------------------

def test_defaults_are_local_and_closed():
    s = Settings(_env_file=None)
    assert s.host == "127.0.0.1"
    assert s.api_token == ""
    assert s.cors_origin_list == [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
    ]


def test_cors_origins_setting_parses_comma_list():
    s = Settings(_env_file=None, cors_origins=" https://a.example , https://b.example,,")
    assert s.cors_origin_list == ["https://a.example", "https://b.example"]


def test_cors_defaults_follow_port():
    s = Settings(_env_file=None, port=9001)
    assert "http://localhost:9001" in s.cors_origin_list


# --- wiring in the real app ----------------------------------------------------

@pytest.fixture(scope="module")
def real_app():
    from backend.main import app  # imported lazily: pulls in chromadb/transformers

    return app


def test_real_app_api_routes_are_guarded(real_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    c = TestClient(real_app)
    # every API route, including the dangerous ones, needs the token
    assert c.get("/api/status").status_code == 401
    assert c.get("/api/schema").status_code == 401
    assert c.get("/api/table/films").status_code == 401
    assert c.post("/api/sql", json={"sql": "SELECT 1"}).status_code == 401
    assert c.post("/api/chat", json={"query": "hi"}).status_code == 401
    assert c.post("/api/index/build", json={"force": True}).status_code == 401
    assert c.post("/api/models", json={"provider": "ollama"}).status_code == 401
    assert c.get("/api/ollama/status").status_code == 401


def test_real_app_public_endpoints(real_app, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    c = TestClient(real_app)
    assert c.get("/api/auth").json() == {"required": True}
    monkeypatch.setattr(settings, "api_token", "")
    assert c.get("/api/auth").json() == {"required": False}


def test_real_app_with_token_works(real_app, db_path, monkeypatch):
    monkeypatch.setattr(settings, "api_token", "s3cret-token")
    c = TestClient(real_app)
    r = c.post(
        "/api/sql",
        json={"sql": "SELECT COUNT(*) FROM films"},
        headers={"Authorization": "Bearer s3cret-token"},
    )
    assert r.status_code == 200 and r.json()["rows"] == [[3]]


def test_real_app_cors_only_allows_own_origins(real_app):
    c = TestClient(real_app)

    def preflight(origin):
        return c.options(
            "/api/sql",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,authorization",
            },
        )

    ok = preflight("http://localhost:8000")
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8000"

    for bad in ("https://evil.example", "http://localhost:9999", "null"):
        assert "access-control-allow-origin" not in preflight(bad).headers, bad
