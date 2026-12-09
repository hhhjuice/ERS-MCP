"""Serve the existing MCP gateway and its binary file endpoints on one origin."""
from urllib.parse import urlsplit

from mcp.server.transport_security import TransportSecurityMiddleware, TransportSecuritySettings
from pydantic import HttpUrl
from rs_tool_contracts.paths import AssetPaths
from starlette.requests import Request
from starlette.responses import Response

from .file_transfer import FileTransfers
from .server import create_server


class _CheckOrigin:
    """Apply the SDK's Host/Origin checks to file transfers as well as MCP messages."""

    def __init__(self, app, settings):
        self.app = app
        self.guard = TransportSecurityMiddleware(settings)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            request = Request(scope)
            origins = request.headers.getlist("origin")
            # The protocol requires 403 for an invalid Origin, including when Host is also invalid.
            if origins and (len(origins) != 1 or origins[0] not in self.guard.settings.allowed_origins):
                response = Response("Invalid Origin header", status_code=403)
            elif len(request.headers.getlist("host")) != 1:
                response = Response("Invalid Host header", status_code=421)
            else:
                response = await self.guard.validate_request(request)
            if response is not None:
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _public_address(host, port, public_base_url):
    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    if public_base_url is None:
        if host in {"", "0.0.0.0", "::", "[::]"}:
            raise ValueError("Set --public-base-url to the address clients use when binding all interfaces")
        authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
        public_base_url = f"http://{authority}:{port}"
    try:
        url = HttpUrl(public_base_url)
    except ValueError:
        raise ValueError("--public-base-url must be an absolute HTTP(S) URL") from None
    if (not url.host or url.host in {"0.0.0.0", "[::]"} or url.port == 0 or url.username is not None
            or url.password is not None or url.query is not None or url.fragment is not None):
        raise ValueError("--public-base-url must identify a reachable host and omit credentials, query and fragment")
    return str(url).rstrip("/")


def create_http_app(gateway, *, host="127.0.0.1", port=8000, public_base_url=None, max_upload_bytes=1024 ** 3):
    if max_upload_bytes <= 0:
        raise ValueError("--max-upload-bytes must be positive")
    base = _public_address(host, port, public_base_url)
    public = urlsplit(base)
    authorities = {public.netloc}
    # Accept either spelling of an explicit default port in a Host header.
    if public.port is None:
        authorities.add(f"{public.netloc}:{443 if public.scheme == 'https' else 80}")
    if public_base_url is None and public.hostname in {"localhost", "127.0.0.1", "::1"}:
        for alias in ("localhost", "127.0.0.1", "[::1]"):
            authorities.add(f"{alias}:{port}")
            if port == 80:
                authorities.add(alias)
    settings = TransportSecuritySettings(
        allowed_hosts=sorted(authorities),
        allowed_origins=sorted(f"{public.scheme}://{authority}" for authority in authorities),
    )
    if gateway.backends or gateway.local or gateway._tools:
        raise RuntimeError("create_http_app requires an unstarted gateway so confined input policy applies to all backends")
    gateway.input_policy = "confined"
    transfers = FileTransfers(AssetPaths.from_environment(allow_absolute_inputs=False), base, max_upload_bytes)
    app = create_server(gateway, transfers=transfers).streamable_http_app(
        stateless_http=True, transport_security=settings, custom_starlette_routes=transfers.routes(),
    )
    app.add_middleware(_CheckOrigin, settings=settings)
    return app
