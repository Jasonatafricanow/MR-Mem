"""Vendored minimal pure-stdlib slice of LCE-Longitudinal-Cognition-Engine.

Upstream repository: https://github.com/Jasonatafricanow/LCE-Longitudinal-Cognition-Engine
Pinned commit: 5228475d4cce7403078963695e2a98776f4fec24
License: MIT (Copyright (c) Jasonatafricanow)

Contains only the curated pure standard-library leaf slice required by
``mr_mem.integrations.lce_path_a`` (contracts, ``reference_memory.contracts``
trimmed to ``AuthorizedSelectedSupport``, store, core, cognition.worktree,
cognition.external).
"""

from __future__ import annotations

from mr_mem._vendor.lce.cognition.external import PrecomputedDraftInput, PrecomputedDraftIntake
from mr_mem._vendor.lce.cognition.worktree import DraftRevision, DraftRevisionStore
from mr_mem._vendor.lce.contracts.baseline import Baseline, BaselineHistory
from mr_mem._vendor.lce.contracts.external_memory import MemoryItemView
from mr_mem._vendor.lce.store.sqlite_store import SqliteBaselineStore

VENDORED_LCE_COMMIT = "5228475d4cce7403078963695e2a98776f4fec24"
VENDORED_LCE_LICENSE = "MIT"

__all__ = [
    "VENDORED_LCE_COMMIT",
    "VENDORED_LCE_LICENSE",
    "Baseline",
    "BaselineHistory",
    "DraftRevision",
    "DraftRevisionStore",
    "MemoryItemView",
    "PrecomputedDraftInput",
    "PrecomputedDraftIntake",
    "SqliteBaselineStore",
]
