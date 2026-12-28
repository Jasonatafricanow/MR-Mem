#!/usr/bin/env python3
"""Semantic anti-entropy ratchet for MR-Mem Phase-2 dehydration.

Enforces structural & semantic invariants (no arbitrary LOC or file-count caps):
1. TrueSpan SQLite schema compatibility: exact ``CREATE TABLE`` count == 18 in
   ``src/mr_mem_aml/truespan/`` (0 ad-hoc table proliferation).
2. Zero exam/benchmark/fixture stopwords or nouns in ``src/`` string literals.
3. Zero ``# noqa: BLE001`` or broad silent ``except Exception:`` swallowers in
   ``src/mr_mem_aml/truespan/`` (excluding frozen ``defer_compile.py`` worker loop).
4. Zero eager ``mr_mem.memory.*`` load and zero eager D5/D6/stretch module load
   (``project_tree``, ``stretch``, ``inspiration_trigger``, ``sidecar_coordinator``,
   ``sleep_protocol``, ``bitemporal_a4r``) on ``import mr_mem_aml.truespan.service``,
   and zero passive D5/D6 sidecar load (``project_tree``, ``inspiration_trigger``,
   ``sidecar_coordinator``, ``sleep_protocol``, ``bitemporal_a4r``) on routine
   point-query ``add()`` + ``search()``.
5. ``src/mr_mem_aml/server.py:do_POST`` McCabe cyclomatic complexity ``C901 <= 20``.
"""

from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRUESPAN_ROOT = SRC_ROOT / "mr_mem_aml" / "truespan"

EXPECTED_TRUESPAN_TABLES = 18
MAX_DO_POST_C901 = 20

# Banned benchmark / fixture nouns & exam stopwords that must never appear in src/ literals.
BANNED_FIXTURE_LITERALS: tuple[str, ...] = (
    "SLQ-Suite",
    "规则名",
    "测试账号",
    "调试域名",
    "暗语",
    "联络暗语",
    "小区",
    "口号",
    "活动口号",
    "腰花",
    "星瀚",
    "云珀",
    "玄鲸",
    "青屿",
)

CREATE_TABLE_RE = re.compile(
    r"\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)


def _iter_non_docstring_string_nodes(tree: ast.AST) -> list[ast.Constant]:
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstring_nodes.add(id(first.value))
    out: list[ast.Constant] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_nodes
        ):
            out.append(node)
    return out


def check_truespan_table_count() -> list[str]:
    tables: list[tuple[str, str]] = []
    for py in sorted(TRUESPAN_ROOT.glob("*.py")):
        text = py.read_text(encoding="utf-8")
        for match in CREATE_TABLE_RE.finditer(text):
            tables.append((py.name, match.group(1)))
    if len(tables) != EXPECTED_TRUESPAN_TABLES:
        return [
            f"[FAIL] truespan CREATE TABLE count is {len(tables)}, "
            f"expected {EXPECTED_TRUESPAN_TABLES}: {tables}"
        ]
    return []


def check_zero_fixture_stopwords() -> list[str]:
    errors: list[str] = []
    for py in sorted(SRC_ROOT.rglob("*.py")):
        if "_vendor" in py.parts:
            continue
        text = py.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(py))
        rel = py.relative_to(REPO_ROOT)
        for node in _iter_non_docstring_string_nodes(tree):
            val = str(node.value)
            for banned in BANNED_FIXTURE_LITERALS:
                if banned == val or (len(banned) >= 3 and banned in val):
                    errors.append(
                        f"[FAIL] Banned fixture/exam literal {banned!r} in {rel}:{node.lineno}"
                    )
    return errors


def check_zero_silent_swallowers() -> list[str]:
    errors: list[str] = []
    for py in sorted(TRUESPAN_ROOT.glob("*.py")):
        if py.name == "defer_compile.py":
            continue
        text = py.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and re.search(r"#\s*noqa\b.*BLE001", tok.string):
                errors.append(
                    f"[FAIL] Forbidden '# noqa: BLE001' in truespan/{py.name}:{tok.start[0]}"
                )
        tree = ast.parse(text, filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in {"Exception", "BaseException"}
            )
            if not is_broad:
                continue
            has_call_or_raise = any(
                isinstance(sub, (ast.Raise, ast.Call))
                for stmt in node.body
                for sub in ast.walk(stmt)
            )
            if not has_call_or_raise:
                errors.append(
                    f"[FAIL] Silent broad except swallower in truespan/{py.name}:{node.lineno}"
                )
    return errors


def check_lazy_imports_and_passive_hot_path() -> list[str]:
    probe = """
import sys, tempfile
from pathlib import Path
import mr_mem_aml.truespan.service as svc_mod
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode

eager_mem = [m for m in sys.modules if m.startswith("mr_mem.memory.")]
eager_sidecar_mods = {
    "mr_mem_aml.truespan.project_tree",
    "mr_mem_aml.truespan.stretch",
    "mr_mem_aml.truespan.inspiration_trigger",
    "mr_mem_aml.truespan.sidecar_coordinator",
    "mr_mem_aml.truespan.sleep_protocol",
    "mr_mem_aml.truespan.bitemporal_a4r",
}
passive_sidecar_mods = {
    "mr_mem_aml.truespan.project_tree",
    "mr_mem_aml.truespan.inspiration_trigger",
    "mr_mem_aml.truespan.sidecar_coordinator",
    "mr_mem_aml.truespan.sleep_protocol",
    "mr_mem_aml.truespan.bitemporal_a4r",
}
eager_sidecar = sorted(m for m in sys.modules if m in eager_sidecar_mods)
if eager_mem or eager_sidecar:
    print(f"EAGER_LOAD mem={eager_mem} sidecar={eager_sidecar}")
    sys.exit(2)

with tempfile.TemporaryDirectory() as td:
    svc = svc_mod.TrueSpanV41Service(
        sqlite_path=Path(td) / "ratchet.sqlite",
        compile_profile="work",
        encode_fn=local_ngram_encode,
        encoder_id="ratchet-ngram",
        vector_dim=512,
    )
    try:
        svc.add({
            "request_id": "r1",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [
                {
                    "role": "user",
                    "content": "网关健康检查与超时阈值巡检。",
                    "timestamp": "2026-12-01T10:00:00Z",
                }
            ],
        })
        svc.search({"user_id": "u1", "query": "网关健康检查的超时阈值是多少"})
    finally:
        svc.close()

passive_mem = [m for m in sys.modules if m.startswith("mr_mem.memory.")]
passive_sidecar = sorted(m for m in sys.modules if m in passive_sidecar_mods)
if passive_mem or passive_sidecar:
    print(f"PASSIVE_LOAD mem={passive_mem} sidecar={passive_sidecar}")
    sys.exit(3)
print("OK")
"""
    env = dict(os.environ)
    src_str = str(SRC_ROOT)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        detail = (proc.stdout + "\n" + proc.stderr).strip()
        return [
            f"[FAIL] Lazy import / passive search isolation failed (rc={proc.returncode}): {detail}"
        ]
    return []


def _mccabe_complexity(func_node: ast.FunctionDef) -> int:
    complexity = 1
    for node in ast.walk(func_node):
        if isinstance(
            node,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.IfExp,
                ast.comprehension,
            ),
        ):
            complexity += len(node.ifs) + 1 if isinstance(node, ast.comprehension) else 1
        elif isinstance(node, ast.BoolOp):
            complexity += len(node.values) - 1
        elif isinstance(node, ast.Match):
            complexity += len(node.cases)
    return complexity


def check_do_post_complexity() -> list[str]:
    server_py = SRC_ROOT / "mr_mem_aml" / "server.py"
    tree = ast.parse(server_py.read_text(encoding="utf-8"), filename=str(server_py))
    do_post_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "do_POST"
    ]
    if not do_post_nodes:
        return ["[FAIL] Could not locate do_POST in src/mr_mem_aml/server.py"]
    errors: list[str] = []
    for node in do_post_nodes:
        c901 = _mccabe_complexity(node)
        if c901 > MAX_DO_POST_C901:
            errors.append(
                f"[FAIL] server.py:do_POST:{node.lineno} "
                f"McCabe complexity is {c901} > {MAX_DO_POST_C901}"
            )
    return errors


def main() -> int:
    checks = (
        ("truespan CREATE TABLE == 18", check_truespan_table_count),
        ("0 fixture/exam stopwords in src/", check_zero_fixture_stopwords),
        ("0 BLE001 / silent broad except in truespan/", check_zero_silent_swallowers),
        (
            "0 eager mr_mem.memory or passive D5/D6 sidecar load",
            check_lazy_imports_and_passive_hot_path,
        ),
        ("server.py:do_POST C901 <= 20", check_do_post_complexity),
    )
    all_errors: list[str] = []
    for label, fn in checks:
        errs = fn()
        if errs:
            all_errors.extend(errs)
        else:
            print(f"[PASS] {label}")
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        return 1
    print("All semantic anti-entropy ratchets passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
