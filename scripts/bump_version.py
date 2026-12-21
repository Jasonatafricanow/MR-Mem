#!/usr/bin/env python3
"""Bump MR-Mem version across all manifests in lockstep.

Usage:
    python scripts/bump_version.py 0.4.7
    python scripts/bump_version.py 0.4.7 --dry-run
    python scripts/bump_version.py 0.4.7 --tag
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
OCI_RE = re.compile(r"ghcr\.io/jasonatafricanow/mr-mem:\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?")


def _replace_once(path: Path, pattern: str, replacement: str, *, dry_run: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Expected 1 match in {path.relative_to(ROOT)}, found {count}")
    changed = new_text != text
    if changed and not dry_run:
        path.write_text(new_text, encoding="utf-8", newline="\n")
    return changed


def _update_json_version(path: Path, version: str, *, dry_run: bool) -> bool:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    data["version"] = version
    if path.name == "server.json":
        for pkg in data.get("packages", []):
            reg_type = pkg.get("registryType")
            if reg_type == "oci":
                base = pkg["identifier"].rsplit(":", 1)[0]
                pkg["identifier"] = f"{base}:{version}"
            elif reg_type == "pypi":
                pkg["version"] = version
    new_raw = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    changed = new_raw != raw
    if changed and not dry_run:
        path.write_text(new_raw, encoding="utf-8", newline="\n")
    return changed


def _update_oci_tags(path: Path, version: str, *, dry_run: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    new_text = OCI_RE.sub(f"ghcr.io/jasonatafricanow/mr-mem:{version}", text)
    changed = new_text != text
    if changed and not dry_run:
        path.write_text(new_text, encoding="utf-8", newline="\n")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump MR-Mem version across manifests.")
    parser.add_argument("version", help="New version (e.g. 0.4.7 or v0.4.7)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned changes without writing files",
    )
    parser.add_argument(
        "--tag",
        action="store_true",
        help="Commit bumped files and create annotated git tag v<version>",
    )
    args = parser.parse_args()

    version = args.version.lstrip("v")
    if not SEMVER_RE.match(version):
        print(f"error: invalid version '{args.version}'", file=sys.stderr)
        return 2

    touched = [
        (
            "pyproject.toml",
            _replace_once(
                ROOT / "pyproject.toml",
                r'^version = "[^"]+"',
                f'version = "{version}"',
                dry_run=args.dry_run,
            ),
        ),
        (
            "src/mr_mem/__init__.py",
            _replace_once(
                ROOT / "src/mr_mem/__init__.py",
                r'^__version__ = "[^"]+"',
                f'__version__ = "{version}"',
                dry_run=args.dry_run,
            ),
        ),
        ("server.json", _update_json_version(ROOT / "server.json", version, dry_run=args.dry_run)),
        (
            "sdk/js/package.json",
            _update_json_version(ROOT / "sdk/js/package.json", version, dry_run=args.dry_run),
        ),
        (
            "gemini-extension.json",
            _update_json_version(ROOT / "gemini-extension.json", version, dry_run=args.dry_run),
        ),
        ("README.md", _update_oci_tags(ROOT / "README.md", version, dry_run=args.dry_run)),
        (
            "README.zh-CN.md",
            _update_oci_tags(ROOT / "README.zh-CN.md", version, dry_run=args.dry_run),
        ),
        ("llms.txt", _update_oci_tags(ROOT / "llms.txt", version, dry_run=args.dry_run)),
    ]

    prefix = "[dry-run] " if args.dry_run else ""
    for name, changed in touched:
        state = "updated" if changed else "unchanged"
        print(f"{prefix}{name}: {state}")

    if args.tag:
        if args.dry_run:
            print(f"[dry-run] would commit and create tag v{version}")
            return 0
        paths = [name for name, _ in touched]
        subprocess.run(["git", "-C", str(ROOT), "add", *paths], check=True)
        subprocess.run(
            ["git", "-C", str(ROOT), "commit", "-m", f"chore(release): bump version to v{version}"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(ROOT), "tag", "-a", f"v{version}", "-m", f"v{version}"],
            check=True,
        )
        print(
            f"Created commit and tag v{version}. "
            f"Push with: git push && git push origin v{version}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
