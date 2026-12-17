"""Static contract guard for scripts/agent_tools/mcp_search.py.

Ensures the read-only ``search`` tool cannot write/delete/exec files and that both
``search`` and ``write`` declare all four explicit boolean MCP ToolAnnotations.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MCP_SEARCH = ROOT / "scripts" / "agent_tools" / "mcp_search.py"
FORBIDDEN_ATTRS = frozenset(
    {
        "open",
        "write",
        "writelines",
        "write_text",
        "write_bytes",
        "unlink",
        "remove",
        "rmdir",
        "system",
        "Popen",
        "run",
    }
)
FORBIDDEN_NAMES = frozenset({"open", "exec", "eval"})
REQUIRED_HINTS = frozenset({"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"})


def _load_functions() -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(MCP_SEARCH.read_text(encoding="utf-8"))
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _annotation_kwargs(func: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, object]:
    for dec in func.decorator_list:
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "annotations" and isinstance(kw.value, ast.Call):
                    return {
                        akw.arg: akw.value.value
                        for akw in kw.value.keywords
                        if akw.arg is not None and isinstance(akw.value, ast.Constant)
                    }
    return {}


def test_mcp_search_is_strictly_readonly() -> None:
    funcs = _load_functions()
    assert "search" in funcs
    assert "_run_readonly" in funcs
    for fname in ("search", "_run_readonly"):
        for sub in ast.walk(funcs[fname]):
            if not isinstance(sub, ast.Call):
                continue
            if isinstance(sub.func, ast.Attribute):
                assert sub.func.attr not in FORBIDDEN_ATTRS, f"{fname} calls .{sub.func.attr}()"
            elif isinstance(sub.func, ast.Name):
                assert sub.func.id not in FORBIDDEN_NAMES, f"{fname} calls {sub.func.id}()"


def test_mcp_search_and_write_declare_all_four_boolean_hints() -> None:
    funcs = _load_functions()
    search_hints = _annotation_kwargs(funcs["search"])
    assert set(search_hints) == REQUIRED_HINTS
    assert all(isinstance(v, bool) for v in search_hints.values())
    assert search_hints["readOnlyHint"] is True
    assert search_hints["destructiveHint"] is False

    write_hints = _annotation_kwargs(funcs["write"])
    assert set(write_hints) == REQUIRED_HINTS
    assert all(isinstance(v, bool) for v in write_hints.values())
    assert write_hints["readOnlyHint"] is False
    assert write_hints["destructiveHint"] is False
