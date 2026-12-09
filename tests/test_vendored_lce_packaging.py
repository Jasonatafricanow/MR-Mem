"""Tests for vendored LCE slice, PyPI-clean packaging metadata, and mr-mem-aml check."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

from mr_mem._vendor.lce import VENDORED_LCE_COMMIT, VENDORED_LCE_LICENSE
from mr_mem.contracts import Scope, ScopeDomain
from mr_mem.integrations.lce_path_a import LcePathA
from mr_mem.memory.contracts import MemoryLifecycle, SemanticMemoryCandidate
from mr_mem.memory.source import SourceRef
from mr_mem.memory.store import CanonicalMemoryStore
from mr_mem_aml.__main__ import _check
from mr_mem_aml.config import RuntimeConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_and_requirements_have_no_direct_git_url() -> None:
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "git+http" not in pyproject_text
    data = tomllib.loads(pyproject_text)
    assert data["project"]["dependencies"] == []
    assert data["project"]["optional-dependencies"]["lce"] == []
    assert data["project"]["scripts"]["mr-mem-mcp"] == "mr_mem.mcp_server:main"

    req_text = (REPO_ROOT / "requirements-server.txt").read_text(encoding="utf-8")
    assert ".[aml]" in req_text
    assert ".[aml,lce]" not in req_text
    assert "git+http" not in req_text

    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert " git " not in dockerfile_text
    assert "ca-certificates" in dockerfile_text
    assert "rm -rf /var/lib/apt/lists/*" in dockerfile_text


def test_vendored_lce_metadata_and_fallback(tmp_path: Path, monkeypatch) -> None:
    assert VENDORED_LCE_COMMIT == "5228475d4cce7403078963695e2a98776f4fec24"
    assert VENDORED_LCE_LICENSE == "MIT"

    # Simulate an environment where external `lce` is NOT installed.
    for mod_name in list(sys.modules):
        if mod_name == "lce" or mod_name.startswith("lce."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "lce", None)

    scope = Scope(ScopeDomain.USER, user_id="u-vendored")
    canonical_path = tmp_path / "memory.sqlite"
    store = CanonicalMemoryStore(canonical_path)
    try:
        from datetime import UTC, datetime

        from mr_mem import SemanticAdmissionService

        now = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)
        ref = SourceRef("aml", "s1", "rec-1", now, fingerprint="a" * 64)

        class _Clock:
            def now(self):
                return now

        class _Sources:
            def current_ref(self, s, r):
                return ref if s == scope and r == ref else None

        svc = SemanticAdmissionService(
            store=store, sources=_Sources(), clock=_Clock(), origin_runtime_id="rt-test"
        )
        res = svc.admit(
            SemanticMemoryCandidate(
                semantic_id="sem-1",
                scope=scope,
                content="User switched to SQLite.",
                source_refs=(ref,),
                compiler_version="test-v1",
            )
        )
        assert res.lifecycle is MemoryLifecycle.ACTIVE
        mem_id = res.memory_id
    finally:
        store.close()

    with LcePathA(canonical_path=canonical_path, lce_root=tmp_path / "lce", scope=scope) as lce:
        bid = lce.commit(
            question="Which DB does the user use?",
            summary="User switched to SQLite.",
            support=(mem_id,),
        )
        assert bid
        accepted = lce.accepted()
        assert len(accepted) == 1
        assert accepted[0].content == "User switched to SQLite."
        assert accepted[0].evidence_complete is True


def test_check_cli_does_not_crash_without_external_lce(tmp_path: Path, monkeypatch, capsys) -> None:
    for mod_name in list(sys.modules):
        if mod_name == "lce" or mod_name.startswith("lce."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "lce", None)

    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={
            "type": "command",
            "argv": [sys.executable, "-c", 'print(\'{"ok": true}\')'],
            "timeout": 10,
        },
    )
    rc = _check(cfg)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["lce"] == "vendored (5228475)"
