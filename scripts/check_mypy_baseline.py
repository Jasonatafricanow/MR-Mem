"""Monotonic no-regression mypy gate for MR-Mem active TrueSpan modules."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "scripts" / "mypy-baseline.json"
ERROR_RE = re.compile(r"^(.*?\.py):\d+(?::\d+)?: error: .*  \[([^\]]+)\]$")


def _run_mypy() -> tuple[Counter[str], str, int]:
    bin_path = os.environ.get("MYPY_BIN")
    base = [bin_path] if bin_path else [sys.executable, "-m", "mypy"]
    env = dict(os.environ)
    env["MYPYPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("MYPYPATH", ""))))
    cmd = [
        *base,
        "--python-version",
        "3.12",
        "--ignore-missing-imports",
        "--explicit-package-bases",
        "--follow-imports=silent",
        "src/mr_mem_aml/truespan",
    ]
    proc = subprocess.run(
        cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False
    )
    output = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    counts: Counter[str] = Counter()
    for line in output.splitlines():
        match = ERROR_RE.match(line)
        if not match:
            continue
        p = Path(match.group(1))
        p = p if p.is_absolute() else ROOT / p
        try:
            rel = p.resolve().relative_to(ROOT.resolve())
        except ValueError:
            rel = p
        counts[f"{rel.as_posix()}|{match.group(2)}"] += 1
    return counts, output, proc.returncode


def main() -> int:
    raw = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["entries"]
    allowed = {str(k): int(v) for k, v in raw.items()}
    current, output, returncode = _run_mypy()
    if returncode not in {0, 1}:
        sys.stderr.write(output)
        return returncode
    regressions = [
        (k, n, allowed.get(k, 0)) for k, n in sorted(current.items()) if n > allowed.get(k, 0)
    ]
    base_total, cur_total = sum(allowed.values()), sum(current.values())
    print(f"Mypy debt: current={cur_total}, baseline={base_total}")
    for key, count, limit in regressions:
        print(f"Mypy regression: {key}: current={count}, allowed={limit}", file=sys.stderr)
    if regressions:
        return 1
    if cur_total < base_total:
        print(f"Mypy debt reduced by {base_total - cur_total} finding(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
