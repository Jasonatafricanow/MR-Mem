"""Compatibility facade over `store.py` (L1), `retrieval.py` (D2), and `readout.py` (D3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .contract import CompiledSB, tokenize_mixed
from .readout import build_forget_safe_span_accessor, expand_and_deref_d3
from .retrieval import (
    _RETROSPECTIVE_HORIZON_QUERY_RE,
    SMALL_CORPUS_N_THRESHOLD,
    D2QueryMasks,
    D2RetrievalResult,
    D2ScoringParams,
    SaturatedBM25,
    SimpleBM25,
    TrueSpanIndex,
    _compute_whitened_null_z_detailed,
    _is_substantive_standing_query,
    _robust_null_scale,
    _trimmed_bg_std,
    compute_whitened_null_z,
    dewrap_query,
    hybrid_norm_score,
    retrieve_d2_seeds,
)
from .segmenter import Span
from .store import (
    SpanAssetRef,
    StoredSB,
    TrueSpanStore,
    format_sb_display_text,
    format_sb_index_text,
    format_span_text,
    normalize_span_asset,
)


class TrueSpanReadout(TrueSpanIndex):
    """Backward-compatible facade composing `TrueSpanIndex` (D2) with `readout.expand_and_deref_d3` (D3)."""

    _format_span_text = staticmethod(format_span_text)
    _format_sb_display_text = staticmethod(format_sb_display_text)
    _format_sb_index_text = staticmethod(format_sb_index_text)

    def retrieve_pure_mechanism(
        self, raw_query: str, *,
        z_sig: float = 3.5, z_span_or: float | None = 5.0, z_dir_or: float | None = 4.5,
        sup_deref_z: float | None = 1.8, raw_fallback_z: float | None = 5.3,
        dag_hop2_z: float | None = 2.1,
        stage_d_siblings: dict[int, set[int]] | None = None, stage_d_z: float | None = None,
        allow_fallback_argmax: bool = False,
        enable_hot_tail: bool = True, small_corpus_min_cos: float = 0.50,
        active_sb_mask: np.ndarray | None = None, visible_span_mask: np.ndarray | None = None,
        sb_full_visible_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compose D2 (`retrieval.retrieve_d2_seeds`) -> D3 (`readout.expand_and_deref_d3`)."""
        d2_res = retrieve_d2_seeds(
            self, raw_query,
            params=D2ScoringParams(z_sig, z_span_or, z_dir_or, allow_fallback_argmax, enable_hot_tail, small_corpus_min_cos),
            masks=D2QueryMasks(active_sb_mask, visible_span_mask, sb_full_visible_mask),
        )
        return expand_and_deref_d3(
            self.store, self, d2_res,
            sup_deref_z=sup_deref_z, raw_fallback_z=raw_fallback_z, dag_hop2_z=dag_hop2_z,
            stage_d_siblings=stage_d_siblings,
            stage_d_z=stage_d_z, enable_hot_tail=enable_hot_tail,
        )


__all__ = [
    "CompiledSB", "D2QueryMasks", "D2RetrievalResult", "D2ScoringParams",
    "SMALL_CORPUS_N_THRESHOLD", "SaturatedBM25", "SimpleBM25", "Span", "SpanAssetRef",
    "StoredSB", "TrueSpanIndex", "TrueSpanReadout", "TrueSpanStore",
    "_RETROSPECTIVE_HORIZON_QUERY_RE", "_compute_whitened_null_z_detailed",
    "_is_substantive_standing_query", "_robust_null_scale",
    "_trimmed_bg_std",
    "build_forget_safe_span_accessor", "compute_whitened_null_z", "dewrap_query",
    "expand_and_deref_d3", "hybrid_norm_score", "normalize_span_asset",
    "retrieve_d2_seeds", "tokenize_mixed",
]
