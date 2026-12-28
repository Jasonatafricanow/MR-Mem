"""S0 orthogonal architecture decoupling & D2/D3 contract isolation tests."""

from __future__ import annotations

import ast
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.readout import (
    D3ReadoutBundle,
    D3ReadoutRequest,
    execute_d3_readout,
    expand_and_deref_d3,
)
from mr_mem_aml.truespan.retrieval import (
    D2QueryMasks,
    D2RetrievalResult,
    D2ScoringParams,
    TrueSpanIndex,
    retrieve_d2_seeds,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.store import TrueSpanStore

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRUESPAN_ROOT = SRC_ROOT / "mr_mem_aml" / "truespan"


def _run_isolated_import_probe(code: str) -> str:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (
        proc.returncode == 0
    ), f"Probe failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
    return proc.stdout.strip()


def _top_level_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                imported.add("." * node.level + mod)
            else:
                imported.add(mod)
    return imported


def _make_sample_store() -> TrueSpanStore:
    store = TrueSpanStore()
    sp1 = Span(
        span_id="M1.1",
        msg_id="M1",
        msg_idx=1,
        part_idx=1,
        session_id="s1",
        role="user",
        speaker="User",
        timestamp="2026-06-01T10:00:00Z",
        kind="prose",
        full_text="We initially chose PostgreSQL for the ledger database.",
    )
    sp2 = Span(
        span_id="M2.1",
        msg_id="M2",
        msg_idx=2,
        part_idx=1,
        session_id="s1",
        role="user",
        speaker="User",
        timestamp="2026-06-02T10:00:00Z",
        kind="prose",
        full_text="We migrated the ledger database from PostgreSQL to SQLite WAL.",
    )
    sp3 = Span(
        span_id="M3.1",
        msg_id="M3",
        msg_idx=3,
        part_idx=1,
        session_id="s2",
        role="user",
        speaker="User",
        timestamp="2026-06-03T10:00:00Z",
        kind="prose",
        full_text="Ops team insists the ledger database must stay on distributed CockroachDB.",
    )
    sp4 = Span(
        span_id="M4.1",
        msg_id="M4",
        msg_idx=4,
        part_idx=1,
        session_id="s2",
        role="user",
        speaker="User",
        timestamp="2026-06-04T10:00:00Z",
        kind="prose",
        full_text="Always reply concisely in bullet points without filler.",
    )
    store.ingest_window(
        [sp1, sp2, sp3, sp4],
        [
            CompiledSB(
                id="B1",
                session_id="s1",
                spans=["M1.1"],
                text="Initial ledger database choice was PostgreSQL.",
                standing=False,
            ),
            CompiledSB(
                id="B2",
                session_id="s1",
                spans=["M2.1"],
                text="Ledger database migrated to SQLite WAL mode.",
                standing=False,
                updates=["B1"],
            ),
            CompiledSB(
                id="B3",
                session_id="s2",
                spans=["M3.1"],
                text="Ops team prefers keeping the ledger database on CockroachDB.",
                standing=False,
                contradicts=["B2"],
            ),
            CompiledSB(
                id="B4",
                session_id="s2",
                spans=["M4.1"],
                text="Always reply concisely in bullet points.",
                standing=True,
            ),
        ],
    )
    return store


def test_store_module_imports_zero_numpy() -> None:
    store_py = TRUESPAN_ROOT / "store.py"
    imports = _top_level_imports(store_py)
    assert not any(m == "numpy" or m.startswith("numpy.") for m in imports)
    out = _run_isolated_import_probe(
        "import sys, mr_mem_aml.truespan.store as st; "
        "assert 'numpy' not in sys.modules, 'numpy loaded by store.py'; "
        "assert hasattr(st, 'TrueSpanStore') and hasattr(st, 'snapshot_truespan_store'); "
        "print('OK')"
    )
    assert out == "OK"


def test_context_renderer_imports_zero_internal_truespan_modules() -> None:
    cr_py = TRUESPAN_ROOT / "context_renderer.py"
    imports = _top_level_imports(cr_py)
    assert not any(
        m.startswith(".") or m.startswith("mr_mem_aml.truespan") for m in imports
    ), f"Unexpected internal imports in context_renderer.py: {imports}"
    out = _run_isolated_import_probe(
        "import sys, mr_mem_aml.truespan.context_renderer as cr; "
        "loaded = [m for m in sys.modules if m.startswith('mr_mem_aml.truespan.') "
        "and m != 'mr_mem_aml.truespan.context_renderer']; "
        "assert not loaded, f'Unexpected truespan imports: {loaded}'; "
        "assert hasattr(cr, 'assemble_search_presentation'); "
        "print('OK')"
    )
    assert out == "OK"


def test_service_module_zero_top_level_tenant_pool_import() -> None:
    svc_py = TRUESPAN_ROOT / "service.py"
    imports = _top_level_imports(svc_py)
    assert not any("tenant_pool" in m for m in imports), f"Cycle still present: {imports}"
    out = _run_isolated_import_probe(
        "import sys, mr_mem_aml.truespan.service; "
        "assert 'mr_mem_aml.truespan.tenant_pool' not in sys.modules; "
        "print('OK')"
    )
    assert out == "OK"


def test_d2_retrieve_seeds_standalone_contract_and_immutability() -> None:
    store = _make_sample_store()
    index = TrueSpanIndex(
        store,
        lambda texts: local_ngram_encode(texts, dim=256),
        compile_profile="work",
    )
    d2 = retrieve_d2_seeds(
        index,
        "Which database does the ledger use now SQLite WAL?",
        params=D2ScoringParams(z_sig=3.5, small_corpus_min_cos=0.35),
        masks=D2QueryMasks(),
    )
    assert isinstance(d2, D2RetrievalResult)
    assert d2.active_sb_count == 4
    assert d2.valid_span_count == 4
    assert d2.small_store_matched is True
    assert 1 in d2.base_seed_bis  # N2 (SQLite WAL)
    assert d2.z_scores.shape == (4,)
    assert d2.z_sp.shape == (4,)
    assert d2.z_sp_all.shape == (4,)
    assert d2.raw_cos_sb.shape == (4,)
    assert d2.raw_cos_sp.shape == (4,)
    assert d2.b_sb.shape == (4,)
    assert d2.b_sp.shape == (4,)
    assert d2.core_query in d2.query_vecs
    assert d2.mcq_meta["option_count"] == 0

    with pytest.raises(dataclasses.FrozenInstanceError):
        d2.active_sb_count = 0  # type: ignore[misc]


def test_d3_expand_and_execute_standalone_without_calling_d2() -> None:
    store = _make_sample_store()
    index = TrueSpanIndex(
        store,
        lambda texts: local_ngram_encode(texts, dim=256),
        compile_profile="work",
    )
    n_sbs = len(store.blocks)
    n_sps = len(store.spans)
    # Construct a synthetic frozen D2 result seeding ONLY N1 (index 0) without invoking D2.
    synthetic_d2 = D2RetrievalResult(
        core_query="ledger database migration",
        q_toks_core=frozenset({"ledger", "database", "migration"}),
        eff_sb_mask=np.ones(n_sbs, dtype=np.float32),
        eff_sp_mask=np.ones(n_sps, dtype=np.float32),
        full_sb_vis=np.ones(n_sbs, dtype=np.float32),
        active_sb_count=n_sbs,
        valid_span_count=n_sps,
        z_scores=np.array([4.5, 4.2, 1.0, 0.2], dtype=np.float32),
        z_sp=np.array([4.1, 3.8, 0.5, 0.1], dtype=np.float32),
        z_sp_all=np.array([4.1, 3.8, 0.5, 0.1], dtype=np.float32),
        z_sp_opt_max=None,
        raw_cos_sb=np.array([0.8, 0.75, 0.3, 0.1], dtype=np.float32),
        raw_cos_sp=np.array([0.8, 0.75, 0.3, 0.1], dtype=np.float32),
        b_sb=np.zeros(n_sbs, dtype=np.float32),
        b_sp=np.zeros(n_sps, dtype=np.float32),
        base_seed_bis=(0,),
        standing_woken_bis=(),
        hot_tail_sidxs=(),
    )

    expanded = expand_and_deref_d3(store, index, synthetic_d2, enable_hot_tail=False)
    # N1 (0) -> forward-folds via updated_by to N2 (1) -> symmetric contradicts pulls N3 (2).
    assert expanded["sb_indices"] == [0, 1, 2]
    assert expanded["conflict_pairs"] == [("N2", "N3")]
    assert set(expanded["span_indices"]) == {0, 1, 2}

    bundle = execute_d3_readout(
        store,
        index,
        D3ReadoutRequest(
            query="ledger database migration",
            preset_cfg={"z_sig": 3.8, "sup_deref_z": 1.8, "raw_fallback_z": 5.3, "dag_hop2_z": 2.1},
            include_spans=True,
        ),
        precomputed_d2=synthetic_d2,
    )
    assert isinstance(bundle, D3ReadoutBundle)
    assert bundle.abstained is False
    assert [s["global_id"] for s in bundle.summaries] == ["N1", "N2", "N3"]
    assert [sp["span_id"] for sp in bundle.spans] == ["M1.1", "M2.1", "M3.1"]
    assert bundle.conflict_pairs == [["N2", "N3"]]
    # Active non-superseded standing block (N4) is surfaced as a compact stem by D3 independently.
    assert [st["global_id"] for st in bundle.standing_blocks] == ["N4"]
    assert bundle.standing_blocks[0]["spans"] == []

    with pytest.raises(dataclasses.FrozenInstanceError):
        bundle.abstained = True  # type: ignore[misc]
