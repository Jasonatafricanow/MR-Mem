"""MR-Mem: standalone Memory runtime extracted from Mind Runtime.

Uses PEP 562 lazy re-exports so importing lightweight subpackages such as
``mr_mem.contracts.compile_profile`` does not eagerly load ``mr_mem.memory.*``.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.4.6"

_CONTRACT_EXPORTS = frozenset({"Scope", "ScopeDomain", "SyncFields"})

_MEMORY_EXPORTS = frozenset(
    {
        "AdmissionDisposition",
        "CanonicalMemoryStore",
        "Clock",
        "CommittedMemory",
        "DeterministicExtractor",
        "DurableFactReader",
        "EmbeddingIdentity",
        "EmbeddingProvider",
        "MemoryAdmissionResult",
        "MemoryAdmissionService",
        "MemoryAttention",
        "MemoryCandidate",
        "MemoryConflict",
        "MemoryCore",
        "MemoryCoreSelectionError",
        "MemoryExtractor",
        "MemoryLifecycle",
        "MemoryProductStore",
        "MemoryProvenance",
        "MemoryRerankCandidate",
        "MemoryReranker",
        "MemoryRetrievalQuery",
        "MemoryRetrievalService",
        "MemorySurfaceBudget",
        "MemoryThread",
        "PendingStatus",
        "PendingWorkingEvidence",
        "PendingWorkingOverlay",
        "ResolvedMemory",
        "RetrievalProvider",
        "RetrievalProviderUnavailable",
        "RetrievedMemoryCandidate",
        "SemanticAdmissionService",
        "SemanticMemoryCandidate",
        "SourceEvidence",
        "SourceObservation",
        "SourceRef",
        "SourceRefReader",
        "ThreadAutoUpdateService",
        "ThreadProjectionCompiler",
        "ThreadSemanticEvent",
        "ThreadSignal",
        "ThreadSignalAction",
        "ThreadStatus",
        "ThreadUpdatePort",
        "memory_identity",
        "projection_target",
        "validate_vector",
    }
)

__all__ = sorted(_CONTRACT_EXPORTS | _MEMORY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _CONTRACT_EXPORTS:
        mod = importlib.import_module("mr_mem.contracts")
    elif name in _MEMORY_EXPORTS:
        mod = importlib.import_module("mr_mem.memory")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
