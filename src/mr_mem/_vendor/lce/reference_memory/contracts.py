"""Curated minimal slice of LCE Reference Memory contracts.

Only ``AuthorizedSelectedSupport`` is required by MR-Mem's vendored LCE Path A
substrate (unused upstream dataclasses and Protocols are omitted).
"""

from __future__ import annotations

from dataclasses import dataclass


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, slots=True)
class AuthorizedSelectedSupport:
    """One explicitly authorized immutable state selected for cognition."""

    block_id: str
    state_id: str

    def __post_init__(self) -> None:
        _require_text(self.block_id, "block_id")
        _require_text(self.state_id, "state_id")
