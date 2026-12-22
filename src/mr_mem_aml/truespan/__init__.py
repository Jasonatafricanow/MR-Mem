"""TrueSpan v4.1.1 / v4.3 Unified (cold+hot dual-mode kernel, SQLite WAL, multi-tenant security & purge).

Uses lazy PEP 562 re-exports so pure-stdlib security modules
(``mr_mem_aml.truespan.security``) can be imported without optional ``[aml]``
dependencies such as ``numpy``.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "4.3.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # bitemporal_a4r
    "A4RConfig": ("mr_mem_aml.truespan.bitemporal_a4r", "A4RConfig"),
    "AuthorityProfile": ("mr_mem_aml.truespan.bitemporal_a4r", "AuthorityProfile"),
    "BitemporalA4RRuntime": ("mr_mem_aml.truespan.bitemporal_a4r", "BitemporalA4RRuntime"),
    "BitemporalBlock": ("mr_mem_aml.truespan.bitemporal_a4r", "BitemporalBlock"),
    "LineTrajectory": ("mr_mem_aml.truespan.bitemporal_a4r", "LineTrajectory"),
    "pareto_admit_and_converge": ("mr_mem_aml.truespan.bitemporal_a4r", "pareto_admit_and_converge"),
    # contract
    "COMPILE_PROFILES": ("mr_mem_aml.truespan.contract", "COMPILE_PROFILES"),
    "STATIC_SYSTEM_PREFIX_END": ("mr_mem_aml.truespan.contract", "STATIC_SYSTEM_PREFIX_END"),
    "CompiledSB": ("mr_mem_aml.truespan.contract", "CompiledSB"),
    "ContractViolation": ("mr_mem_aml.truespan.contract", "ContractViolation"),
    "allows_state_mutation": ("mr_mem_aml.truespan.contract", "allows_state_mutation"),
    "build_repair_prompt": ("mr_mem_aml.truespan.contract", "build_repair_prompt"),
    "build_window_prompt": ("mr_mem_aml.truespan.contract", "build_window_prompt"),
    "close_orphan_assistant_evidence": ("mr_mem_aml.truespan.contract", "close_orphan_assistant_evidence"),
    "extract_noop_span_ids": ("mr_mem_aml.truespan.contract", "extract_noop_span_ids"),
    "lint_sb_text": ("mr_mem_aml.truespan.contract", "lint_sb_text"),
    "parse_and_lock_window": ("mr_mem_aml.truespan.contract", "parse_and_lock_window"),
    "resolve_compile_profile": ("mr_mem_aml.truespan.contract", "resolve_compile_profile"),
    "sanitize_sb_text_numbers": ("mr_mem_aml.truespan.contract", "sanitize_sb_text_numbers"),
    "split_static_dynamic_prompt": ("mr_mem_aml.truespan.contract", "split_static_dynamic_prompt"),
    "strip_reasoning_think_tags": ("mr_mem_aml.truespan.contract", "strip_reasoning_think_tags"),
    # engine
    "SaturatedBM25": ("mr_mem_aml.truespan.engine", "SaturatedBM25"),
    "SimpleBM25": ("mr_mem_aml.truespan.engine", "SimpleBM25"),
    "SpanAssetRef": ("mr_mem_aml.truespan.engine", "SpanAssetRef"),
    "StoredSB": ("mr_mem_aml.truespan.engine", "StoredSB"),
    "TrueSpanReadout": ("mr_mem_aml.truespan.engine", "TrueSpanReadout"),
    "TrueSpanStore": ("mr_mem_aml.truespan.engine", "TrueSpanStore"),
    "compute_whitened_null_z": ("mr_mem_aml.truespan.engine", "compute_whitened_null_z"),
    "dewrap_query": ("mr_mem_aml.truespan.engine", "dewrap_query"),
    "hybrid_norm_score": ("mr_mem_aml.truespan.engine", "hybrid_norm_score"),
    "tokenize_mixed": ("mr_mem_aml.truespan.engine", "tokenize_mixed"),
    # runtime_modes
    "DynamicSessionRuntime": ("mr_mem_aml.truespan.runtime_modes", "DynamicSessionRuntime"),
    "FastLibraryBuilder": ("mr_mem_aml.truespan.runtime_modes", "FastLibraryBuilder"),
    "local_ngram_encode": ("mr_mem_aml.truespan.runtime_modes", "local_ngram_encode"),
    # segmenter
    "VALID_SOURCE_KINDS": ("mr_mem_aml.truespan.segmenter", "VALID_SOURCE_KINDS"),
    "Span": ("mr_mem_aml.truespan.segmenter", "Span"),
    "chunk_exchange_windows": ("mr_mem_aml.truespan.segmenter", "chunk_exchange_windows"),
    "classify_piece_source_kind": ("mr_mem_aml.truespan.segmenter", "classify_piece_source_kind"),
    "is_longform_essay_text": ("mr_mem_aml.truespan.segmenter", "is_longform_essay_text"),
    "presegment_messages": ("mr_mem_aml.truespan.segmenter", "presegment_messages"),
    "render_spans_for_prompt": ("mr_mem_aml.truespan.segmenter", "render_spans_for_prompt"),
    "segment_single_message": ("mr_mem_aml.truespan.segmenter", "segment_single_message"),
    # service & storage
    "READOUT_PRESETS": ("mr_mem_aml.truespan.service", "READOUT_PRESETS"),
    "VALID_ADD_FALLBACK_MODES": ("mr_mem_aml.truespan.service", "VALID_ADD_FALLBACK_MODES"),
    "TrueSpanV41Service": ("mr_mem_aml.truespan.service", "TrueSpanV41Service"),
    "span_content_sha256": ("mr_mem_aml.truespan.service", "span_content_sha256"),
    "span_dedup_key": ("mr_mem_aml.truespan.service", "span_dedup_key"),
    "SCHEMA_VERSION": ("mr_mem_aml.truespan.storage_sqlite", "SCHEMA_VERSION"),
    "SQLiteTrueSpanRepository": ("mr_mem_aml.truespan.storage_sqlite", "SQLiteTrueSpanRepository"),
    # zero-LLM migration & duplicate-span cleanup
    "cleanup_duplicate_spans": ("mr_mem_aml.truespan.migration", "cleanup_duplicate_spans"),
    "migrate_mrmem_vector_to_truespan": (
        "mr_mem_aml.truespan.migration",
        "migrate_mrmem_vector_to_truespan",
    ),
    "read_mrmem_vector_entries": ("mr_mem_aml.truespan.migration", "read_mrmem_vector_entries"),
    # v4.3 security, multi-tenant pool, and cascade purge
    "AuditLedger": ("mr_mem_aml.truespan.security", "AuditLedger"),
    "ForbiddenRequest": ("mr_mem_aml.truespan.security", "ForbiddenRequest"),
    "InvalidRequest": ("mr_mem_aml.truespan.security", "InvalidRequest"),
    "Principal": ("mr_mem_aml.truespan.security", "Principal"),
    "PrincipalAuthPolicy": ("mr_mem_aml.truespan.security", "PrincipalAuthPolicy"),
    "PrivacyPolicy": ("mr_mem_aml.truespan.security", "PrivacyPolicy"),
    "project_search_abstract_only": ("mr_mem_aml.truespan.security", "project_search_abstract_only"),
    "scrub_compiler_prompt": ("mr_mem_aml.truespan.security", "scrub_compiler_prompt"),
    "scrub_ingest_payload": ("mr_mem_aml.truespan.security", "scrub_ingest_payload"),
    "TenantTrueSpanPool": ("mr_mem_aml.truespan.tenant_pool", "TenantTrueSpanPool"),
    "extract_tenant_id": ("mr_mem_aml.truespan.tenant_pool", "extract_tenant_id"),
    "tenant_dir": ("mr_mem_aml.truespan.tenant_pool", "tenant_dir"),
    "tenant_sqlite_path": ("mr_mem_aml.truespan.tenant_pool", "tenant_sqlite_path"),
    "is_sb_contaminated": ("mr_mem_aml.truespan.purge", "is_sb_contaminated"),
    "purge_truespan_store": ("mr_mem_aml.truespan.purge", "purge_truespan_store"),
    # v4.3 body inline proposal fast-path
    "ADMISSION_PATH_FALLBACK": ("mr_mem_aml.truespan.body_proposal", "ADMISSION_PATH_FALLBACK"),
    "ADMISSION_PATH_FAST": ("mr_mem_aml.truespan.body_proposal", "ADMISSION_PATH_FAST"),
    "ADMISSION_PATH_REPAIRED": ("mr_mem_aml.truespan.body_proposal", "ADMISSION_PATH_REPAIRED"),
    "PIGGYBACK_STATIC_PREFIX_END": ("mr_mem_aml.truespan.body_proposal", "PIGGYBACK_STATIC_PREFIX_END"),
    "PROPOSAL_CLOSE_TAG": ("mr_mem_aml.truespan.body_proposal", "PROPOSAL_CLOSE_TAG"),
    "PROPOSAL_OPEN_TAG": ("mr_mem_aml.truespan.body_proposal", "PROPOSAL_OPEN_TAG"),
    "PROPOSAL_SCHEMA_VERSION": ("mr_mem_aml.truespan.body_proposal", "PROPOSAL_SCHEMA_VERSION"),
    "VALID_PROPOSAL_ACTIONS": ("mr_mem_aml.truespan.body_proposal", "VALID_PROPOSAL_ACTIONS"),
    "AdmissionResult": ("mr_mem_aml.truespan.body_proposal", "AdmissionResult"),
    "BodyProposalItem": ("mr_mem_aml.truespan.body_proposal", "BodyProposalItem"),
    "BodySemanticProposal": ("mr_mem_aml.truespan.body_proposal", "BodySemanticProposal"),
    "ExtractedBodyProposal": ("mr_mem_aml.truespan.body_proposal", "ExtractedBodyProposal"),
    "admit_or_fallback": ("mr_mem_aml.truespan.body_proposal", "admit_or_fallback"),
    "build_body_piggyback_instruction": ("mr_mem_aml.truespan.body_proposal", "build_body_piggyback_instruction"),
    "build_body_piggyback_static_prefix": ("mr_mem_aml.truespan.body_proposal", "build_body_piggyback_static_prefix"),
    "estimate_prompt_tokens": ("mr_mem_aml.truespan.body_proposal", "estimate_prompt_tokens"),
    "extract_and_strip_body_proposal": ("mr_mem_aml.truespan.body_proposal", "extract_and_strip_body_proposal"),
    "parse_body_proposal": ("mr_mem_aml.truespan.body_proposal", "parse_body_proposal"),
    "proposal_from_compiled_wire": ("mr_mem_aml.truespan.body_proposal", "proposal_from_compiled_wire"),
    "split_body_piggyback_instruction": ("mr_mem_aml.truespan.body_proposal", "split_body_piggyback_instruction"),
    # v4.3 Surface-1 emergent Project Tree & label-free Surface-3 discovery
    "ProjectNode": ("mr_mem_aml.truespan.project_tree", "ProjectNode"),
    "ProjectTreeConfig": ("mr_mem_aml.truespan.project_tree", "ProjectTreeConfig"),
    "ProjectTreeForest": ("mr_mem_aml.truespan.project_tree", "ProjectTreeForest"),
    "ScarRecord": ("mr_mem_aml.truespan.project_tree", "ScarRecord"),
    "SubLineNode": ("mr_mem_aml.truespan.project_tree", "SubLineNode"),
    "ModuleSOP": ("mr_mem_aml.truespan.tree_store", "ModuleSOP"),
    "PersistedTreeNode": ("mr_mem_aml.truespan.tree_store", "PersistedTreeNode"),
    "SQLiteProjectTreeStore": ("mr_mem_aml.truespan.tree_store", "SQLiteProjectTreeStore"),
    "TreeMountRequest": ("mr_mem_aml.truespan.tree_mount", "TreeMountRequest"),
    "project_tree_abstract_only": ("mr_mem_aml.truespan.tree_mount", "project_tree_abstract_only"),
    "Surface3DiscoveryConfig": (
        "mr_mem_aml.truespan.surface3_cohorts",
        "Surface3DiscoveryConfig",
    ),
    "Surface3DiscoveryResult": (
        "mr_mem_aml.truespan.surface3_cohorts",
        "Surface3DiscoveryResult",
    ),
    "UnlabeledSurface3Cohort": (
        "mr_mem_aml.truespan.surface3_cohorts",
        "UnlabeledSurface3Cohort",
    ),
    "build_emergent_project_trees": ("mr_mem_aml.truespan.project_tree", "build_emergent_project_trees"),
    "classify_domain_surface_orthogonality": (
        "mr_mem_aml.truespan.surface3_cohorts",
        "classify_domain_surface_orthogonality",
    ),
    "discover_unlabeled_surface3_cohorts": (
        "mr_mem_aml.truespan.surface3_cohorts",
        "discover_unlabeled_surface3_cohorts",
    ),
    "extract_event_frame": ("mr_mem_aml.truespan.tree_anchors", "extract_event_frame"),
    "merge_surface3_groups": ("mr_mem_aml.truespan.surface3_cohorts", "merge_surface3_groups"),
    # v4.3 proactive inspiration trigger contract, lineage-root ledger & pre-turn piggyback
    "DEFAULT_INSPIRATION_TTL_DAYS": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "DEFAULT_INSPIRATION_TTL_DAYS",
    ),
    "EPISTEMIC_DOWNGRADE_PREFIX": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "EPISTEMIC_DOWNGRADE_PREFIX",
    ),
    "HardGateResult": ("mr_mem_aml.truespan.inspiration_trigger", "HardGateResult"),
    "InspirationCandidate": ("mr_mem_aml.truespan.inspiration_trigger", "InspirationCandidate"),
    "InspirationMaterial": ("mr_mem_aml.truespan.inspiration_trigger", "InspirationMaterial"),
    "InspirationRecord": ("mr_mem_aml.truespan.inspiration_trigger", "InspirationRecord"),
    "RejectedInspiration": ("mr_mem_aml.truespan.inspiration_trigger", "RejectedInspiration"),
    "SQLiteInspirationStore": ("mr_mem_aml.truespan.inspiration_trigger", "SQLiteInspirationStore"),
    "canonical_lineage_root": ("mr_mem_aml.truespan.inspiration_trigger", "canonical_lineage_root"),
    "check_inspiration_hard_gates": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "check_inspiration_hard_gates",
    ),
    "compute_cohort_root_signature": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "compute_cohort_root_signature",
    ),
    "compute_pairwise_root_signature": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "compute_pairwise_root_signature",
    ),
    "discover_sleep_inspirations": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "discover_sleep_inspirations",
    ),
    "revalidate_pending_inspirations": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "revalidate_pending_inspirations",
    ),
    "select_preturn_inspiration_piggyback": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "select_preturn_inspiration_piggyback",
    ),
    "settle_inspiration_feedback": (
        "mr_mem_aml.truespan.inspiration_trigger",
        "settle_inspiration_feedback",
    ),
    "AgySubscriptionCompilerBackend": (
        "mr_mem_aml.truespan.compiler_backends",
        "AgySubscriptionCompilerBackend",
    ),
    "GeminiBatchCompilerBackend": (
        "mr_mem_aml.truespan.compiler_backends",
        "GeminiBatchCompilerBackend",
    ),
    "StatelessAPICompilerBackend": (
        "mr_mem_aml.truespan.compiler_backends",
        "StatelessAPICompilerBackend",
    ),
    "build_compiler_backend": (
        "mr_mem_aml.truespan.compiler_backends",
        "build_compiler_backend",
    ),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
