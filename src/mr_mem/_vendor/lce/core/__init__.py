"""Vendored LCE core engine slice."""

from mr_mem._vendor.lce.core.engine import LceCore
from mr_mem._vendor.lce.core.equivalence import (
    is_content_equivalent,
    is_support_equivalent,
    support_snapshot_identity,
)

__all__ = [
    "LceCore",
    "is_content_equivalent",
    "is_support_equivalent",
    "support_snapshot_identity",
]
