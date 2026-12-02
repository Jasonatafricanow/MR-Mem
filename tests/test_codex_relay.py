import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import codex_relay


@pytest.mark.parametrize("succeeds", [True, False])
def test_measured_relay_bypasses_the_answer_cache_and_runs_once(
    tmp_path, monkeypatch, capsysbinary, succeeds
):
    prompt = "sample input"
    key = hashlib.sha256(f"{codex_relay.MODEL}:{codex_relay.EFFORT}\0{prompt}".encode()).hexdigest()
    (tmp_path / f"{key}.txt").write_text("previous", encoding="utf-8")
    monkeypatch.setenv("CODEX_RELAY_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("RELAY_REUSE", "1")
    monkeypatch.setattr(codex_relay, "find_codex", lambda: "codex")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if succeeds:
            Path(argv[argv.index("-o") + 1]).write_text("fresh", encoding="utf-8")
        return SimpleNamespace(returncode=int(not succeeds), stdout=b"", stderr=b"failed")

    monkeypatch.setattr(codex_relay.subprocess, "run", run)
    stdin = io.BytesIO(prompt.encode())
    monkeypatch.setattr(codex_relay.sys, "stdin", SimpleNamespace(buffer=stdin))
    codex_relay.main()
    assert capsysbinary.readouterr().out == b"previous"
    assert not calls

    stdin.seek(0)
    if succeeds:
        codex_relay.main(fresh_once=True)
        assert capsysbinary.readouterr().out == b"fresh"
    else:
        with pytest.raises(SystemExit, match="failed"):
            codex_relay.main(fresh_once=True)
    assert len(calls) == 1
