MUSE RESEARCH — PHONE-FIRST STARTER

What this is
- A minimal MCP-over-HTTP server starter.
- One harmless tool: research_health.
- Bearer-token protection for the MCP endpoint.
- A public /health check for the hosting platform.

What this is NOT
- It is not deployed, tested, or connected to Muse.
- It does not search the web, fetch URLs, access onion sites, or run Tor.
- It does not contain credentials or your personal information.
- It does not modify anything on your Windows laptop.

Why research/Tor are not enabled yet
The earlier design requires strict allowlists, SSRF protection, verified Tor-instance
isolation, and default-deny outbound networking. A free prototype host cannot simply
be assumed to satisfy those requirements. This starter deliberately fails closed.

Next
1. Create a GitHub repository and upload the files in this ZIP.
2. Connect that repository to a hosting service that supports Docker.
3. Set MUSE_MCP_TOKEN as a secret environment variable on the host. Do not put
   the token in GitHub, this ZIP, or ChatGPT.
4. Confirm /health works, then test the MCP endpoint with an authorized client.
5. Only after that should we add tightly limited clearnet research tools. Tor remains
   disabled until its isolation and egress controls can be demonstrated.

MCP endpoint
The Python MCP SDK Streamable HTTP endpoint uses /mcp by default.
The server listens on the PORT environment variable (default 10000).

Important
This is a starting package, not a security certification or deployment-ready
Tor research system. Keep the original Windows backup untouched.
