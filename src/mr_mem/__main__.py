"""Run the MR-Mem stdio MCP server via ``python -m mr_mem``."""

from __future__ import annotations

import sys

from .mcp_server import main

if __name__ == "__main__":
    sys.exit(main())
