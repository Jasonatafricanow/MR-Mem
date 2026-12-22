"""Monotonic no-regression Ruff C901/lint gate for MR-Mem."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "scripts" / "ruff-baseline.json"
FORBIDDEN_CODES = {"F821", "BLE001"}


def _run_ruff() -> list[dict[str, object]]:
    bin_path = os.environ.get("RUFF_BIN")
    base = [bin_path] if bin_path else [sys.executable, "-m", "ruff"]
    cmd = [
        *base,
        "check",
        "src",
        "tests",
        "scripts/check_ruff_baseline.py",
        "scripts/check_mypy_baseline.py",
        "--extend-select",
        "C901",
        "--output-format=json",
    ]
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if proc.returncode not in {0, 1}:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(proc.returncode)
    return json.loads(proc.stdout or "[]")


def _key(item: dict[str, object]) -> str:
    p = Path(str(item["filename"]))
    try:
        rel = p.resolve().relative_to(ROOT.resolve())
    except ValueError:
        rel = p
    return f"{rel.as_posix()}|{item['code']}"


def main() -> int:
    raw = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["entries"]
    allowed = {str(k): int(v) for k, v in raw.items()}
    current = Counter(_key(item) for item in _run_ruff())
    forbidden = sorted(
        k for k, n in current.items() if n > 0 and k.rsplit("|", 1)[-1] in FORBIDDEN_CODES
    )
    regressions = [
        (k, n, allowed.get(k, 0)) for k, n in sorted(current.items()) if n > allowed.get(k, 0)
    ]
    base_total, cur_total = sum(allowed.values()), sum(current.values())
    print(f"Ruff debt: current={cur_total}, baseline={base_total}")
    for key in forbidden:
        print(f"Forbidden Ruff finding: {key}: {current[key]}", file=sys.stderr)
    for key, count, limit in regressions:
        print(f"Ruff regression: {key}: current={count}, allowed={limit}", file=sys.stderr)
    if forbidden or regressions:
        return 1
    if cur_total < base_total:
        print(f"Ruff debt reduced by {base_total - cur_total} finding(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
