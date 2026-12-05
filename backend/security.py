"""
Access control for the API.

Two modes, chosen by whether API_TOKEN is set:

  * Token set   -> every /api/* request must send ``Authorization: Bearer <token>``.
  * No token    -> /api/* is loopback-only: the client must connect from this
                   machine AND the Host header must be localhost / 127.0.0.1 / ::1.
                   The Host check blocks DNS-rebinding, where a malicious web page
                   points its own domain at 127.0.0.1 to reach a local server as
                   if it were same-origin (CORS does not help against that).

The HTML page and static files are public so the browser can load the UI and show
the token prompt; they contain no data. GET /api/auth is public too and only
reports whether a token is required.
"""

import ipaddress
import secrets
from typing import Optional
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from backend.config import settings

PUBLIC_API_PATHS = {"/api/auth"}


def is_loopback_address(addr: Optional[str]) -> bool:
    """True for 'localhost' and loopback IPs (127.0.0.0/8, ::1, ::ffff:127.x)."""
    if not addr:
        return False
    addr = addr.strip().strip("[]").lower()
    if addr == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _hostname_from_host_header(value: Optional[str]) -> Optional[str]:
    """'localhost:8000' -> 'localhost'; '[::1]:8000' -> '::1'."""
    if not value:
        return None
    try:
        return urlsplit("//" + value.strip()).hostname
    except ValueError:
        return None


def _client_host(request: Request) -> Optional[str]:
    return request.client.host if request.client else None


def token_required() -> bool:
    return bool(settings.api_token.strip())


def validate_startup_config() -> None:
    """Refuse to start exposed to the network without a token."""
    if not is_loopback_address(settings.host) and not token_required():
        raise RuntimeError(
            f"Refusing to start: HOST={settings.host!r} is reachable from other "
            "machines but API_TOKEN is not set. Set API_TOKEN in your .env file "
            "(e.g. the output of `python -c \"import secrets; print(secrets.token_urlsafe(32))\"`), "
            "or set HOST=127.0.0.1 to keep the server local."
        )


def _bearer_token(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" else ""


async def require_api_access(request: Request) -> None:
    """FastAPI dependency applied to the whole app; only guards /api/* paths."""
    path = request.url.path
    if not path.startswith("/api/") or path in PUBLIC_API_PATHS:
        return

    if token_required():
        supplied = _bearer_token(request)
        expected = settings.api_token.strip()
        if not supplied or not secrets.compare_digest(
            supplied.encode(), expected.encode()
        ):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid access token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return

    # No token configured: this machine only.
    if not is_loopback_address(_client_host(request)):
        raise HTTPException(
            status_code=403,
            detail="Remote access is disabled. Set API_TOKEN to allow it.",
        )
    if not is_loopback_address(
        _hostname_from_host_header(request.headers.get("host"))
    ):
        raise HTTPException(
            status_code=403,
            detail="Unexpected Host header. Open the app at http://localhost:"
            f"{settings.port} (or set API_TOKEN to use another hostname).",
        )
