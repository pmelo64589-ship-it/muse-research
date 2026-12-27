import hmac
import json
import os

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
import uvicorn

mcp = FastMCP("Muse Research")


@mcp.tool()
def research_health() -> dict:
    """Return basic service status. This starter has no web or Tor access."""
    return {
        "service": "Muse Research",
        "status": "starter",
        "research_tools_enabled": False,
        "tor_enabled": False,
    }


async def health(request: Request):
    return JSONResponse({
        "service": "Muse Research",
        "status": "online",
        "research_tools_enabled": False,
        "tor_enabled": False,
    })


class BearerAuth:
    """Protect every HTTP route except the simple health check."""
    def __init__(self, app, token: str):
        self.app = app
        self.token = token.encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path") != "/health":
            headers = dict(scope.get("headers", []))
            supplied = headers.get(b"authorization", b"")
            expected = b"Bearer " + self.token
            if not hmac.compare_digest(supplied, expected):
                body = json.dumps({"error": "Unauthorized"}).encode("utf-8")
                response = JSONResponse(
                    {"error": "Unauthorized"},
                    status_code=401,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def main():
    token = os.environ.get("MUSE_MCP_TOKEN", "")
    if len(token) < 32:
        raise RuntimeError(
            "Set MUSE_MCP_TOKEN to a randomly generated secret of at least 32 characters."
        )

    app = mcp.streamable_http_app()
    app.routes.append(Route("/health", health, methods=["GET"]))
    protected_app = BearerAuth(app, token)

    port = int(os.environ.get("PORT", "10000"))
    uvicorn.run(protected_app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
