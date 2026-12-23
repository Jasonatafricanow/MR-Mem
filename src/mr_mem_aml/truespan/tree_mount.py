"""Prefix-Cache-Aligned Subtree Mount Endpoint (`POST /v1/memory/tree` & MCP `memory_tree`).

Parses untrusted payloads once into `TreeMountRequest`, resolves scope-isolated & bitemporally
safe trees via `TrueSpanV41Service.get_or_build_project_forest`, applies text-level `forgets`
entity redaction, and renders 4 strictly volatility-monotonic segments:
1. `trunk_contracts` (repo-wide static contracts, ascending `(sb_num, global_id)`)
2. `repo_guardrails_and_analogies` (repo-wide `*` SOPs + `SURFACE2_ANALOGY`, static across all
   concurrent subagents in the repo regardless of `module_hints`)
3. `module_guardrails` (module-scoped SOPs + `scars` filtered by `module_hints`)
4. `active_frontier` (dynamic tail + opt-in local tentative draft for `include_tentative_run_id`)
"""

from __future__ import annotations

import fnmatch
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

from mr_mem.contracts.compile_profile import CompileProfile

from ._utils import (
    extract_path_repo_and_module,
    extract_scope_repo_slug,
    normalize_branch_run_key,
    parse_branch_state,
    parse_epoch,
    sb_num_sort_key,
)
from .colocated_redaction import build_forgets_text_redactor
from .project_tree import ProjectNode, ProjectTreeForest
from .security import (
    InvalidRequest,
    block_matches_tenant_and_scope,
    extract_explicit_user_id,
    scrub_abstract_only_text,
    should_enforce_shared_user_filter,
)
from .stretch import SQLiteStretchStore
from .tree_anchors import _extract_module_identifiers
from .tree_store import ModuleSOP


def _parse_bounded_int(
    payload: Mapping[str, Any], key: str, *, default: int, lo: int, hi: int
) -> int:
    raw = payload.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise InvalidRequest(f"{key} must be an integer between {lo} and {hi}")
    if raw < lo or raw > hi:
        raise InvalidRequest(f"{key} must be an integer between {lo} and {hi}")
    return raw


def _parse_bool_flag(payload: Mapping[str, Any], key: str, *, default: bool) -> bool:
    raw = payload.get(key, default)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise InvalidRequest(f"{key} must be a boolean")
    return raw


def _opt_str(payload: Mapping[str, Any], key: str, msg: str) -> str | None:
    raw = payload.get(key)
    if raw is not None and not isinstance(raw, str):
        raise InvalidRequest(msg)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


@dataclass(frozen=True)
class TreeMountRequest:
    """Validated request envelope for `POST /v1/memory/tree`."""

    user_id: str
    scope: str | None
    profile_mode: str  # "auto" | "work" | "companion"
    stable_key: str | None
    module_hints: tuple[str, ...]
    query: str
    include_analogies: bool
    include_frontier: bool
    include_tentative_run_id: str | None
    max_contracts: int
    max_scars: int
    max_frontier: int
    as_of: str | None
    disallow_raw_spans: bool
    explicit_user_id: str | None = None

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> TreeMountRequest:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        explicit_user_id = extract_explicit_user_id(payload)
        user_id = explicit_user_id or "default"

        scope = _opt_str(payload, "scope", "scope must be a string")
        raw_prof = payload.get("profile_mode", "auto")
        if not isinstance(raw_prof, str) or raw_prof.strip().lower() not in (
            "auto",
            "work",
            "companion",
        ):
            raise InvalidRequest("profile_mode must be 'auto', 'work', or 'companion'")
        profile_mode = raw_prof.strip().lower()
        stable_key = _opt_str(payload, "stable_key", "stable_key must be a string or null")

        raw_hints = payload.get("module_hints")
        hints: list[str] = []
        if raw_hints is not None:
            if isinstance(raw_hints, (str, bytes)) or not isinstance(raw_hints, (list, tuple)):
                raise InvalidRequest("module_hints must be a list of strings")
            for h in raw_hints:
                if not isinstance(h, str):
                    raise InvalidRequest("module_hints must contain only strings")
                hs = h.strip()
                if hs and hs not in hints:
                    hints.append(hs)

        raw_q = payload.get("query", "") or ""
        if not isinstance(raw_q, str):
            raise InvalidRequest("query must be a string")
        tent_run = _opt_str(
            payload, "include_tentative_run_id", "include_tentative_run_id must be a string or null"
        )
        as_of = _opt_str(payload, "as_of", "as_of must be an ISO-8601 string or null")

        disallow_raw = _parse_bool_flag(payload, "disallow_raw_spans", default=False) or (
            enforced_read_tier == "abstract_only"
        )
        return cls(
            user_id=user_id,
            scope=scope,
            profile_mode=profile_mode,
            stable_key=stable_key,
            module_hints=tuple(hints),
            query=raw_q.strip(),
            include_analogies=_parse_bool_flag(payload, "include_analogies", default=True),
            include_frontier=_parse_bool_flag(payload, "include_frontier", default=True),
            include_tentative_run_id=tent_run,
            max_contracts=_parse_bounded_int(payload, "max_contracts", default=12, lo=0, hi=64),
            max_scars=_parse_bounded_int(payload, "max_scars", default=8, lo=0, hi=64),
            max_frontier=_parse_bounded_int(payload, "max_frontier", default=6, lo=0, hi=64),
            as_of=as_of,
            disallow_raw_spans=disallow_raw,
            explicit_user_id=explicit_user_id,
        )


def _render_cache_aligned_blocks(
    *,
    stable_key: str,
    trunk_contracts: list[dict[str, Any]],
    repo_sops: list[dict[str, Any]],
    cross_tree_analogies: list[dict[str, Any]],
    module_sops: list[dict[str, Any]],
    module_scars: list[dict[str, Any]],
    active_frontier: list[dict[str, Any]],
    tentative_drafts: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Render 4 strictly volatility-monotonic text blocks with zero request timestamps/queries."""
    b1_lines = [f"[TRUNK_CONTRACTS:{stable_key}]"]
    for c in trunk_contracts:
        tag = "STANDING" if c.get("standing") else "CLOSED"
        b1_lines.append(f"- {c['global_id']} [{tag}] {c['text']}")

    b2_lines = [f"[REPO_GUARDRAILS_AND_ANALOGIES:{stable_key}]"]
    for sop in repo_sops:
        rtag = " [RATCHET]" if sop.get("ratchet_candidate") else ""
        b2_lines.append(
            f"- {sop['sop_id']}{rtag} avoid={sop['anti_pattern']} -> guard={sop['required_guard']}"
        )
    for an in cross_tree_analogies:
        b2_lines.append(f"- {an['link_id']} analogy={an['rationale']}")

    b3_lines = [f"[MODULE_GUARDRAILS:{stable_key}]"]
    for sop in module_sops:
        rtag = " [RATCHET]" if sop.get("ratchet_candidate") else ""
        b3_lines.append(
            f"- {sop['sop_id']} ({sop['module_glob']}){rtag} "
            f"avoid={sop['anti_pattern']} -> guard={sop['required_guard']}"
        )
    for sc in module_scars:
        b3_lines.append(
            f"- {sc['scar_id']} ({sc['kind']}) rupture={sc['rupture_summary']} -> guard={sc['guard_summary']}"
        )

    b4_lines = [f"[ACTIVE_FRONTIER:{stable_key}]"]
    for fr in active_frontier:
        b4_lines.append(f"- {fr['global_id']} {fr['text']}")
    for td in tentative_drafts:
        b4_lines.append(f"- {td['global_id']} [TENTATIVE] {td['text']}")

    return [
        {"section": "trunk_contracts", "text": "\n".join(b1_lines)},
        {"section": "repo_guardrails_and_analogies", "text": "\n".join(b2_lines)},
        {"section": "module_guardrails", "text": "\n".join(b3_lines)},
        {"section": "active_frontier", "text": "\n".join(b4_lines)},
    ]


def project_tree_abstract_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed abstract-only projection for `/v1/memory/tree` (zero raw spans, URIs, or PII)."""
    scrub = lambda t: scrub_abstract_only_text(str(t or ""))  # noqa: E731

    def _clean_sops(items: Any) -> list[dict[str, Any]]:
        return [
            {
                "sop_id": s["sop_id"], "module_glob": s.get("module_glob", "*"),
                "trigger_condition": scrub(s.get("trigger_condition", "")),
                "anti_pattern": scrub(s.get("anti_pattern", "")),
                "required_guard": scrub(s.get("required_guard", "")),
                "ratchet_candidate": bool(s.get("ratchet_candidate")),
                "recurrence_count": int(s.get("recurrence_count", 1)),
            }
            for s in (items or ()) if isinstance(s, Mapping)
        ]

    def _clean_id_text(items: Any) -> list[dict[str, Any]]:
        return [
            {"global_id": x["global_id"], "text": scrub(x.get("text", ""))}
            for x in (items or ()) if isinstance(x, Mapping)
        ]

    out = dict(result)
    out["read_tier"] = "abstract_only"
    out["root_signature"] = scrub(out.get("root_signature"))
    clean_contracts = [
        {"global_id": c["global_id"], "standing": bool(c.get("standing")), "text": scrub(c.get("text"))}
        for c in (out.get("trunk_contracts") or ()) if isinstance(c, Mapping)
    ]
    rga = out.get("repo_guardrails_and_analogies") or {}
    clean_repo_sops = _clean_sops(rga.get("repo_sops"))
    clean_analogies = [
        {"link_id": a["link_id"], "confidence": a.get("confidence", 0.0), "rationale": scrub(a.get("rationale"))}
        for a in (rga.get("cross_tree_analogies") or ()) if isinstance(a, Mapping)
    ]
    mg = out.get("module_guardrails") or {}
    clean_mod_sops = _clean_sops(mg.get("sops"))
    clean_scars = [
        {
            "scar_id": s["scar_id"], "kind": s.get("kind", "contradiction"),
            "falsified_sb_id": s.get("falsified_sb_id"), "refuting_sb_ids": list(s.get("refuting_sb_ids") or ()),
            "module_ids": [], "rupture_summary": scrub(s.get("rupture_summary")),
            "guard_summary": scrub(s.get("guard_summary")),
        }
        for s in (mg.get("scars") or ()) if isinstance(s, Mapping)
    ]
    clean_frontier = _clean_id_text(out.get("active_frontier"))
    clean_tentative = _clean_id_text(out.get("tentative_drafts"))

    out["trunk_contracts"] = clean_contracts
    out["repo_guardrails_and_analogies"] = {
        "repo_sops": clean_repo_sops, "cross_tree_analogies": clean_analogies,
    }
    out["module_guardrails"] = {"sops": clean_mod_sops, "scars": clean_scars}
    out["active_frontier"], out["tentative_drafts"] = clean_frontier, clean_tentative
    out["cache_aligned_blocks"] = _render_cache_aligned_blocks(
        stable_key=str(out.get("stable_key") or ""), trunk_contracts=clean_contracts,
        repo_sops=clean_repo_sops, cross_tree_analogies=clean_analogies,
        module_sops=clean_mod_sops, module_scars=clean_scars,
        active_frontier=clean_frontier, tentative_drafts=clean_tentative,
    )
    return out


def empty_tree_mount_response(req: TreeMountRequest) -> dict[str, Any]:
    sk = req.stable_key or ""
    res: dict[str, Any] = {
        "engine_mode": "truespan_v41", "user_id": req.user_id, "scope": req.scope,
        "profile_mode": "work" if req.profile_mode == "work" else "companion",
        "read_tier": "abstract_only" if req.disallow_raw_spans else "full",
        "matched": False, "tree_id": "", "stable_key": sk, "root_signature": "",
        "children": [], "trunk_contracts": [],
        "repo_guardrails_and_analogies": {"repo_sops": [], "cross_tree_analogies": []},
        "module_guardrails": {"sops": [], "scars": []},
        "active_frontier": [], "tentative_drafts": [],
        "cache_aligned_blocks": _render_cache_aligned_blocks(
            stable_key=sk, trunk_contracts=[], repo_sops=[], cross_tree_analogies=[],
            module_sops=[], module_scars=[], active_frontier=[], tentative_drafts=[],
        ),
    }
    return project_tree_abstract_only(res) if req.disallow_raw_spans else res


def _normalize_hint_tokens(module_hints: tuple[str, ...]) -> set[str]:
    toks: set[str] = set()
    for h in module_hints:
        low = h.strip().lower()
        if not low:
            continue
        toks.add(low)
        _, mk = extract_path_repo_and_module(low)
        if mk:
            toks.add(mk)
            toks.add(mk.replace(".", "_"))
            for part in mk.split("."):
                if len(part) >= 3:
                    toks.add(part)
        for ident in _extract_module_identifiers(low):
            toks.add(ident)
    return toks


def _matches_module_hints(candidates: tuple[str, ...], hint_tokens: set[str]) -> bool:
    if not hint_tokens:
        return True
    for raw in candidates:
        c = raw.strip().lower()
        if not c:
            continue
        if c == "*":
            return True
        _, mk = extract_path_repo_and_module(c)
        c_forms = {c}
        if mk:
            c_forms.add(mk)
            c_forms.update(p for p in mk.split(".") if len(p) >= 3)
        for cf in c_forms:
            for ht in hint_tokens:
                if cf == ht or ht in cf or cf in ht or fnmatch.fnmatch(ht, cf) or fnmatch.fnmatch(cf, ht):
                    return True
    return False


def _select_target_root(
    forest: ProjectTreeForest,
    req: TreeMountRequest,
    hint_tokens: set[str],
) -> ProjectNode | None:
    if not forest.trees:
        return None
    if req.stable_key:
        for t in forest.trees:
            if t.stable_key == req.stable_key:
                return t
            for ch in t.children:
                if ch.stable_key == req.stable_key:
                    return t
        return None
    if req.scope:
        rslug = extract_scope_repo_slug(req.scope)
        if rslug:
            expected = f"pt_work_{rslug}"
            for t in forest.trees:
                if t.stable_key == expected:
                    return t
    if hint_tokens or req.query:
        q_low = req.query.lower()
        scored: list[tuple[int, str, ProjectNode]] = []
        for t in forest.trees:
            score = 0
            sig_low = t.root_signature.lower()
            for ht in hint_tokens:
                if ht in sig_low or ht in t.stable_key:
                    score += 3
            for ch in t.children:
                for ht in hint_tokens:
                    if ht in ch.stable_key or ht in ch.root_signature.lower():
                        score += 2
            for sc in t.scars:
                if _matches_module_hints(sc.module_ids, hint_tokens):
                    score += 1
            if q_low and any(tok in sig_low for tok in q_low.split() if len(tok) >= 2):
                score += 2
            scored.append((score, t.stable_key, t))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[0][2]
    return forest.trees[0]


def _sop_has_live_support(sop: ModuleSOP, store: Any) -> bool:
    if not sop.support_sb_ids:
        return False
    for gid in sop.support_sb_ids:
        blk = store.block_by_id.get(gid)
        if blk is None or blk.lifecycle != "active" or blk.forgets:
            return False
    return True


def _serialize_sop(sop: ModuleSOP, redact: Callable[[str], str]) -> dict[str, Any]:
    return {
        "sop_id": sop.sop_id,
        "module_glob": sop.module_glob,
        "trigger_condition": redact(sop.trigger_condition),
        "anti_pattern": redact(sop.anti_pattern),
        "required_guard": redact(sop.required_guard),
        "ratchet_candidate": bool(sop.ratchet_candidate),
        "recurrence_count": int(sop.recurrence_count),
    }


def execute_tree_mount(
    service: Any,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """Execute `POST /v1/memory/tree` with prefix-cache byte alignment and fail-closed redaction."""
    req = TreeMountRequest.from_payload(payload, enforced_read_tier=enforced_read_tier)
    if req.profile_mode == "auto":
        resolved = service._resolve_profile(
            user_id=req.user_id,
            request_override=None,
            scope=req.scope,
        )
        eff_mode = "work" if resolved is CompileProfile.WORK else "companion"
    else:
        eff_mode = req.profile_mode

    with service._state_lock:
        store = service.runtime.store
        if not store.blocks:
            return empty_tree_mount_response(req)
        scope_index: Mapping[str, Mapping[str, Any]] | None = None
        need_scope_index = req.scope is not None or (
            getattr(service, "tenant_isolation", "shared") == "shared"
            and req.explicit_user_id is not None
        )
        if need_scope_index:
            scope_index = service._read_scope_index_locked()
        enforce_user = should_enforce_shared_user_filter(
            getattr(service, "tenant_isolation", "shared"),
            req.explicit_user_id,
            scope_index,
        )
        is_filtered = enforce_user or req.scope is not None

        st_repo = SQLiteStretchStore(service.sqlite_path)
        stretches = st_repo.load_stretches()
        from .cognition_readout import (
            enrich_tree_mount_with_cognition,
            filter_rejected_sops,
            filter_rejected_stretch_links,
        )
        links = filter_rejected_stretch_links(
            service, st_repo.load_stretch_links(), {st.stretch_id: st for st in stretches}, as_of=req.as_of
        )
        if is_filtered:
            allowed_sb_ids = {
                b.global_id
                for b in store.blocks
                if b.lifecycle == "active"
                and not b.forgets
                and block_matches_tenant_and_scope(
                    b,
                    scope_index,
                    user_id=req.explicit_user_id,
                    scope=req.scope,
                    enforce_user=enforce_user,
                )
            }
            stretches = [
                st
                for st in stretches
                if st.member_sb_ids and all(mid in allowed_sb_ids for mid in st.member_sb_ids)
            ]
            kept_st_ids = {st.stretch_id for st in stretches}
            links = [
                lk
                for lk in links
                if lk.stretch_a_id in kept_st_ids and lk.stretch_b_id in kept_st_ids
            ]

        forest = service.get_or_build_project_forest(
            profile_mode=eff_mode,
            scope=req.scope,
            user_id=(req.explicit_user_id if enforce_user else None),
            as_of=req.as_of,
            stretches=stretches or None,
            stretch_links=links or None,
        )
        hint_tokens = _normalize_hint_tokens(req.module_hints)
        target = _select_target_root(forest, req, hint_tokens)
        if target is None:
            return empty_tree_mount_response(req)

        redact = build_forgets_text_redactor(store)
        sb_by_id = store.block_by_id
        visible_sb_set = set(target.active_sb_ids)

        # 1. `trunk_contracts`: ascending `(sb_num, global_id)`
        trunk_contracts: list[dict[str, Any]] = []
        for gid in sorted(target.contracts, key=sb_num_sort_key)[: req.max_contracts]:
            blk = sb_by_id.get(gid)
            if blk is None or blk.lifecycle != "active" or blk.forgets:
                continue
            trunk_contracts.append({"global_id": gid, "standing": bool(blk.standing), "text": redact(blk.text)})

        all_sops = filter_rejected_sops(
            service,
            [
                s for s in service.get_project_tree_store().load_sops(stable_key=target.stable_key, as_of=req.as_of)
                if _sop_has_live_support(s, store) and set(s.support_sb_ids) <= (visible_sb_set | set(sb_by_id.keys()))
            ],
            as_of=req.as_of,
        )
        if is_filtered:
            # Fail-closed: drop any SOP referencing an SB outside the tenant/scoped tree's active set
            all_sops = [s for s in all_sops if set(s.support_sb_ids) <= visible_sb_set]

        repo_sops = [
            _serialize_sop(s, redact)
            for s in sorted(all_sops, key=lambda x: x.sop_id)
            if s.module_glob == "*"
        ]
        kept_link_ids = {lk.link_id for lk in links}
        analogies_out: list[dict[str, Any]] = []
        if req.include_analogies:
            for an in sorted(forest.cross_tree_analogies, key=lambda x: str(x.get("link_id") or "")):
                if str(an.get("link_id") or "") not in kept_link_ids:
                    continue
                if target.tree_id in (an.get("tree_a_ids") or ()) or target.tree_id in (
                    an.get("tree_b_ids") or ()
                ):
                    analogies_out.append(
                        {
                            "link_id": str(an.get("link_id") or ""),
                            "confidence": float(an.get("confidence") or 0.0),
                            "rationale": redact(str(an.get("rationale") or "")),
                        }
                    )

        # 3. `module_guardrails`: module-scoped SOPs + module-matched scars (sorted by ID)
        mod_sops = [
            _serialize_sop(s, redact)
            for s in sorted(all_sops, key=lambda x: x.sop_id)
            if s.module_glob != "*" and _matches_module_hints((s.module_glob,), hint_tokens)
        ]
        mod_scars: list[dict[str, Any]] = []
        for sc in sorted(target.scars, key=lambda x: x.scar_id):
            if hint_tokens and not _matches_module_hints(sc.module_ids, hint_tokens):
                continue
            mod_scars.append(
                {
                    "scar_id": sc.scar_id,
                    "kind": sc.kind,
                    "falsified_sb_id": sc.falsified_sb_id,
                    "refuting_sb_ids": list(sc.refuting_sb_ids),
                    "module_ids": list(sc.module_ids),
                    "rupture_summary": redact(sc.rupture_summary),
                    "guard_summary": redact(sc.guard_summary),
                }
            )
            if len(mod_scars) >= req.max_scars:
                break

        # 4. `active_frontier` + opt-in local tentative drafts
        frontier_out: list[dict[str, Any]] = []
        if req.include_frontier:
            for gid in sorted(target.frontier, key=sb_num_sort_key)[: req.max_frontier]:
                blk = sb_by_id.get(gid)
                if blk is None or blk.lifecycle != "active" or blk.forgets:
                    continue
                frontier_out.append({"global_id": gid, "text": redact(blk.text)})

        tentative_out: list[dict[str, Any]] = []
        if req.include_tentative_run_id:
            want_key = normalize_branch_run_key(req.include_tentative_run_id)
            for gid in sorted(target.tentative_sb_ids, key=sb_num_sort_key):
                blk = sb_by_id.get(gid)
                if blk is None or blk.lifecycle != "active":
                    continue
                br_state, run_key = parse_branch_state(blk.facets)
                if br_state == "tentative" and run_key == want_key:
                    tentative_out.append({"global_id": gid, "text": redact(blk.text)})

        result: dict[str, Any] = {
            "engine_mode": "truespan_v41", "user_id": req.user_id, "scope": req.scope,
            "profile_mode": eff_mode, "read_tier": "abstract_only" if req.disallow_raw_spans else "full",
            "matched": True, "tree_id": target.tree_id, "stable_key": target.stable_key,
            "root_signature": redact(target.root_signature),
            "children": [
                {"tree_id": c.tree_id, "stable_key": c.stable_key, "root_signature": redact(c.root_signature), "active_sb_count": len(c.active_sb_ids)}
                for c in target.children
            ],
            "trunk_contracts": trunk_contracts,
            "repo_guardrails_and_analogies": {"repo_sops": repo_sops, "cross_tree_analogies": analogies_out},
            "module_guardrails": {"sops": mod_sops, "scars": mod_scars},
            "active_frontier": frontier_out, "tentative_drafts": tentative_out,
            "cache_aligned_blocks": _render_cache_aligned_blocks(
                stable_key=target.stable_key, trunk_contracts=trunk_contracts, repo_sops=repo_sops,
                cross_tree_analogies=analogies_out, module_sops=mod_sops, module_scars=mod_scars,
                active_frontier=frontier_out, tentative_drafts=tentative_out,
            ),
        }
        result = enrich_tree_mount_with_cognition(
            service, result, target_stable_key=target.stable_key, visible_sb_ids=visible_sb_set,
            as_of=req.as_of, include_drafts=bool(payload.get("include_cognition_drafts", False)),
            disallow_raw_spans=req.disallow_raw_spans,
        )

    return project_tree_abstract_only(result) if req.disallow_raw_spans else result


def collect_search_guardrails_locked(
    svc: Any, summaries: Sequence[Mapping[str, Any]], *, as_of_raw: str | None,
    visible_sb_ids: AbstractSet[str], compiled_cognition: Sequence[Mapping[str, Any]] = (),
    max_sops: int = 4, max_scars: int = 3,
) -> dict[str, list[dict[str, Any]]] | None:
    """Strictly read-only SOP/Scar guardrail lookup for search (deduped vs compiled_cognition)."""
    sb_ids = [str(s["global_id"]) for s in summaries if s.get("global_id")]
    if not sb_ids or not svc.sqlite_path.exists():
        return None
    from .cognition_readout import filter_rejected_sops
    from .tree_store import fetch_guardrail_rows_readonly

    raw_sops, raw_scars = fetch_guardrail_rows_readonly(svc.sqlite_path, sb_ids)
    if not raw_sops and not raw_scars:
        return None
    store, sb_set, as_of_ep = svc.runtime.store, set(sb_ids), parse_epoch(as_of_raw)

    def _live(gid: str) -> bool:
        b = store.block_by_id.get(gid)
        return b is not None and b.lifecycle == "active" and not b.forgets and gid in visible_sb_ids

    hit_mods = {
        m
        for g in sb_ids
        if (b := store.block_by_id.get(g))
        for m in _extract_module_identifiers(b.text)
    }
    cog_sbs = {
        frozenset(c.get("supporting_sb_ids") or ())
        for c in compiled_cognition
        if c.get("supporting_sb_ids")
    }
    cog_txts = [str(c.get("content") or "") for c in compiled_cognition]
    cand_sops: list[tuple[int, int, int, str, ModuleSOP]] = []
    seen_s: set[str] = set()
    for sop in raw_sops:
        if sop.sop_id in seen_s or not sop.support_sb_ids:
            continue
        if not all(_live(g) for g in sop.support_sb_ids):
            continue
        if as_of_ep is not None and sop.known_at:
            if (parse_epoch(sop.known_at) or 0.0) > as_of_ep + 1e-6:
                continue
        if any(sop.sop_id in t for t in cog_txts) or (
            frozenset(sop.support_sb_ids) in cog_sbs
            and any(sop.required_guard and sop.required_guard in t for t in cog_txts)
        ):
            continue
        seen_s.add(sop.sop_id)
        mg = sop.module_glob.lower()
        m_hit = sop.module_glob != "*" and any(mg in m or m in mg for m in hit_mods)
        direct = 1 if (set(sop.support_sb_ids) & sb_set) or m_hit else 0
        key_tup = (-direct, -int(sop.ratchet_candidate), -int(sop.recurrence_count), sop.sop_id)
        cand_sops.append((*key_tup, sop))
    cand_sops.sort(key=lambda x: x[:4])
    kept_sops = filter_rejected_sops(svc, [x[4] for x in cand_sops[:max_sops]], as_of=as_of_raw)
    redact = build_forgets_text_redactor(store)
    sops_out = [
        {**_serialize_sop(s, redact), "stable_key": s.stable_key, "known_at": s.known_at}
        for s in kept_sops
    ]
    scars_out: list[dict[str, Any]] = []
    seen_sc: set[str] = set()
    for raw in raw_scars:
        sid, f_id = str(raw.get("scar_id") or ""), str(raw.get("falsified_sb_id") or "")
        refs = [str(x) for x in (raw.get("refuting_sb_ids") or ()) if str(x)]
        if not sid or sid in seen_sc or not f_id or not refs:
            continue
        if not _live(f_id) or not all(_live(g) for g in refs) or not ({f_id, *refs} & sb_set):
            continue
        seen_sc.add(sid)
        scars_out.append({
            "scar_id": sid, "kind": str(raw.get("kind") or ""), "falsified_sb_id": f_id,
            "refuting_sb_ids": refs, "rupture_summary": redact(str(raw.get("rupture_summary") or "")),
            "guard_summary": redact(str(raw.get("guard_summary") or "")),
        })
        if len(scars_out) >= max_scars:
            break
    return {"sops": sops_out, "scars": scars_out} if (sops_out or scars_out) else None


__all__ = [
    "TreeMountRequest",
    "collect_search_guardrails_locked",
    "empty_tree_mount_response",
    "execute_tree_mount",
    "project_tree_abstract_only",
]
