"""TrueSpan v4.1 Unified (cold+hot dual-mode kernel) and Stage D bitemporal A4-R runtime."""

from mr_mem_aml.truespan.bitemporal_a4r import (
    A4RConfig,
    AuthorityProfile,
    BitemporalA4RRuntime,
    BitemporalBlock,
    LineTrajectory,
    pareto_admit_and_converge,
)
from mr_mem_aml.truespan.contract import (
    COMPILE_PROFILES,
    CompiledSB,
    ContractViolation,
    allows_state_mutation,
    build_repair_prompt,
    build_window_prompt,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    lint_sb_text,
    parse_and_lock_window,
    resolve_compile_profile,
    sanitize_sb_text_numbers,
    strip_reasoning_think_tags,
)
from mr_mem_aml.truespan.dual_subspace import (
    build_process_nav_index_artifacts,
    delexicalize_to_process_skeleton,
)
from mr_mem_aml.truespan.engine import (
    SaturatedBM25,
    SimpleBM25,
    StoredSB,
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    dewrap_query,
    hybrid_norm_score,
    tokenize_mixed,
)
from mr_mem_aml.truespan.runtime_modes import (
    DynamicSessionRuntime,
    FastLibraryBuilder,
    local_ngram_encode,
)
from mr_mem_aml.truespan.segmenter import (
    Span,
    chunk_exchange_windows,
    presegment_messages,
    render_spans_for_prompt,
    segment_single_message,
)

__version__ = "4.1.0"

__all__ = [
    "A4RConfig",
    "AuthorityProfile",
    "BitemporalA4RRuntime",
    "BitemporalBlock",
    "COMPILE_PROFILES",
    "CompiledSB",
    "ContractViolation",
    "DynamicSessionRuntime",
    "FastLibraryBuilder",
    "LineTrajectory",
    "SaturatedBM25",
    "SimpleBM25",
    "Span",
    "StoredSB",
    "TrueSpanReadout",
    "TrueSpanStore",
    "allows_state_mutation",
    "build_process_nav_index_artifacts",
    "build_repair_prompt",
    "build_window_prompt",
    "chunk_exchange_windows",
    "close_orphan_assistant_evidence",
    "compute_whitened_null_z",
    "delexicalize_to_process_skeleton",
    "dewrap_query",
    "extract_noop_span_ids",
    "hybrid_norm_score",
    "lint_sb_text",
    "local_ngram_encode",
    "pareto_admit_and_converge",
    "parse_and_lock_window",
    "presegment_messages",
    "render_spans_for_prompt",
    "resolve_compile_profile",
    "sanitize_sb_text_numbers",
    "segment_single_message",
    "strip_reasoning_think_tags",
    "tokenize_mixed",
]
