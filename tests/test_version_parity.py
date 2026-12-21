"""Guard against version drift across Python, JS SDK, and MCP Registry manifests."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import mr_mem

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_versions_stay_in_sync() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]

    assert mr_mem.__version__ == version

    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert server["version"] == version
    oci_pkgs = [p for p in server.get("packages", []) if p.get("registryType") == "oci"]
    assert oci_pkgs, "server.json must declare an OCI package entry"
    for pkg in oci_pkgs:
        assert pkg["identifier"].endswith(f":{version}"), pkg["identifier"]

    pypi_pkgs = [p for p in server.get("packages", []) if p.get("registryType") == "pypi"]
    assert pypi_pkgs, "server.json must declare a PyPI package entry"
    for pkg in pypi_pkgs:
        assert pkg["version"] == version, pkg

    js_pkg = json.loads((ROOT / "sdk" / "js" / "package.json").read_text(encoding="utf-8"))
    assert js_pkg["version"] == version

    gemini_ext = json.loads((ROOT / "gemini-extension.json").read_text(encoding="utf-8"))
    assert gemini_ext["version"] == version
