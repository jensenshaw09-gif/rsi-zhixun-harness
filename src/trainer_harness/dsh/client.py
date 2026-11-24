"""Compatibility entry point; all transport and validation live in mcp_server."""
from .mcp_server import Bridge, NAMES as TOOLS, main


def roster(base_url, key):
    return Bridge(base_url, key).list_tools()["tools"]


if __name__ == "__main__":
    raise SystemExit(main())
