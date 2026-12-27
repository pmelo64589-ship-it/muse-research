import asyncio
import hmac
import json
import os

from ddgs import DDGS
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


mcp = FastMCP(
    "Muse Research",
    transport_security=TransportSecuritySettings(
        allowed_hosts=[
            "muse-research.onrender.com",
            "muse-research.onrender.com:*",
        ],
    ),
)

@mcp.tool()
async def search_web(query: str) -> dict:
    """Search DuckDuckGo and return up to five public web results."""
    query = query.strip()

    if not query or len(query) > 400:
        raise ValueError("Query must be between 1 and 400 characters.")

    try:
        results = await asyncio.to_thread(
            lambda: DDGS(timeout=8).text(
                query,
                region="us-en",
                safesearch="moderate",
                max_results=5,
                backend="duckduckgo",
            )
        )
        return {
            "query": query,
            "results": [
                {
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "snippet": item.get("body", ""),
                }
                for item in results[:5]
            ],
        }
    except Exception:
        raise RuntimeError("DuckDuckGo search failed. Please try again.")


@mcp.tool()
def research_health() -> dict:
    """Return basic service status."""
    return {
        "service": "Muse Research",
        "status": "online",
        "research_tools_enabled": True,
        "tor_enabled": False,
    }


async def health(request: Request):
    return JSONResponse({
        "service": "Muse Research",
        "status": "online",
        "research_tools_enabled": True,
        "tor_enabled": False,
    })


class BearerAuth:
    def __init__(self, app, token: str):
        self.app = app
        self.token = token.encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path") != "/health":
            headers = dict(scope.get("headers", []))
            supplied = headers.get(b"authorization", b"")
            expected = b"Bearer " + self.token

            if not hmac.compare_digest(supplied, expected):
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
        raise RuntimeError("MUSE_MCP_TOKEN must be at least 32 characters.")

    app = mcp.streamable_http_app(
    transport_security=TransportSecuritySettings(
        allowed_hosts=[
            "muse-research.onrender.com",
            "muse-research.onrender.com:*",
        ],
    ),
)
    app.routes.append(Route("/health", health, methods=["GET"]))

    protected_app = BearerAuth(app, token)

    port = int(os.environ.get("PORT", "10000"))
    uvicorn.run(protected_app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()