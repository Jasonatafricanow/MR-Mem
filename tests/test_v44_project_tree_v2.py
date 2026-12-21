"""ProjectTree v2 contract & regression test suite (Slices PT-1 .. PT-5)."""

from __future__ import annotations

from pathlib import Path

from mr_mem_aml.truespan import (
    ProjectNode,
    ProjectTreeConfig,
    ProjectTreeForest,
    SubLineNode,
    Surface3DiscoveryConfig,
    Surface3DiscoveryResult,
    TrueSpanV41Service,
    UnlabeledSurface3Cohort,
    build_emergent_project_trees,
    classify_domain_surface_orthogonality,
    discover_unlabeled_surface3_cohorts,
    extract_event_frame,
    merge_surface3_groups,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode


def _enc(texts: list[str]):
    return local_ngram_encode(texts, dim=256)


def test_pt1_module_split_exports_and_line_budget() -> None:
    """PT-1: project_tree split preserves all public exports and keeps every module < 1050 LOC."""
    truespan_dir = (
        Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
    )
    for fname in ("tree_anchors.py", "project_tree.py", "surface3_cohorts.py"):
        lines = (truespan_dir / fname).read_text(encoding="utf-8").splitlines()
        assert len(lines) < 1050, f"{fname} exceeded 1050 lines ({len(lines)})"

    # Backward-compatible re-exports on both mr_mem_aml.truespan and project_tree
    from mr_mem_aml.truespan import project_tree as pt_mod
    from mr_mem_aml.truespan import surface3_cohorts as s3_mod
    from mr_mem_aml.truespan import tree_anchors as ta_mod

    assert pt_mod.extract_event_frame is ta_mod.extract_event_frame is extract_event_frame
    assert (
        pt_mod.Surface3DiscoveryConfig is s3_mod.Surface3DiscoveryConfig is Surface3DiscoveryConfig
    )
    assert (
        pt_mod.Surface3DiscoveryResult is s3_mod.Surface3DiscoveryResult is Surface3DiscoveryResult
    )
    assert (
        pt_mod.UnlabeledSurface3Cohort is s3_mod.UnlabeledSurface3Cohort is UnlabeledSurface3Cohort
    )
    assert (
        pt_mod.classify_domain_surface_orthogonality
        is s3_mod.classify_domain_surface_orthogonality
        is classify_domain_surface_orthogonality
    )
    assert (
        pt_mod.discover_unlabeled_surface3_cohorts
        is s3_mod.discover_unlabeled_surface3_cohorts
        is discover_unlabeled_surface3_cohorts
    )
    assert pt_mod.merge_surface3_groups is s3_mod.merge_surface3_groups is merge_surface3_groups
    assert all(
        sym is not None
        for sym in (
            ProjectNode,
            ProjectTreeConfig,
            ProjectTreeForest,
            SubLineNode,
            build_emergent_project_trees,
        )
    )


def test_pt1_same_text_contradicts_and_facets_not_swallowed_by_dedup(tmp_path: Path) -> None:
    """PT-1: Same-session same-text commit carrying `contradicts` or `facets` (with no request_id
    and default span_dedup_enabled=True) must NOT be swallowed by window_commits or span_dedup,
    while exact replay of the governance commit remains idempotent."""
    db_path = tmp_path / "pt1_dedup_guard.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    assert svc.span_dedup_enabled is True

    base_msg = [
        {
            "role": "user",
            "timestamp": "2026-12-20T10:00:00Z",
            "content": (
                "在 `truespan/service.py` 缓存路径里直接按默认 `open_wal_sqlite` 删除派生表。"
            ),
        }
    ]
    r1 = svc.add({"user_id": "work_u1", "session_id": "sess_pt1", "messages": base_msg})
    assert r1["status"] == "committed"
    assert len(r1["touched_ids"]) == 1
    n1_id = r1["touched_ids"][0]

    # Same text, same session, NO request_id, now carrying explicit `contradicts=[n1_id]`
    r2 = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "contradicts": [n1_id],
        }
    )
    assert r2["status"] == "committed"
    assert r2["idempotent_hit"] is False
    assert r2["window_sha256"] != r1["window_sha256"]
    assert len(r2["touched_ids"]) == 1
    n2_id = r2["touched_ids"][0]
    assert n2_id != n1_id
    assert n1_id in svc.runtime.store.block_by_id[n2_id].contradicts
    assert n2_id in svc.runtime.store.block_by_id[n1_id].contradicted_by

    # Exact replay of the governance commit hits window_commits idempotently (no duplicate N3)
    r2_replay = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "contradicts": [n1_id],
        }
    )
    assert r2_replay["status"] == "duplicate_replayed"
    assert r2_replay["idempotent_hit"] is True
    assert r2_replay["window_sha256"] == r2["window_sha256"]
    assert r2_replay["touched_ids"] == [n2_id]

    # Same text with explicit `facets` (branch tag) is also not swallowed
    r3 = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "facets": ["br:x"],
        }
    )
    assert r3["status"] == "committed"
    assert r3["window_sha256"] not in (r1["window_sha256"], r2["window_sha256"])
    n3_id = r3["touched_ids"][0]
    assert "br:x" in svc.runtime.store.block_by_id[n3_id].facets

    # Same text with inline_proposal carrying `contradicts` is also not swallowed
    r4 = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": (
                            "证伪直接用默认 open_wal_sqlite 删除派生表：必须显式开启 secure_delete"
                        ),
                        "contradicts": [n1_id],
                    }
                ],
            },
        }
    )
    assert r4["status"] == "committed"
    n4_id = r4["touched_ids"][0]
    assert n1_id in svc.runtime.store.block_by_id[n4_id].contradicts
    assert n4_id in svc.runtime.store.block_by_id[n1_id].contradicted_by

    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()
