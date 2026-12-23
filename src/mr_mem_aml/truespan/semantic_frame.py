"""Structured Semantic Frame Compilation & Topological Representation Benchmark (Path B Research).

Moves beyond natural-language 4-slot summaries toward explicit typed symbolic-relational frames
(`roles + signed predicates + causal transitions + Slice-1 epistemic grounding`) so structural
geometry and topology can be tested honestly without domain-noun or phrasing entanglement.

- Strictly zero-LLM by default (`compile_structured_frame_deterministic`), while supporting an
  optional structured LLM compilation prompt/parser (`build_structured_frame_prompt` /
  `parse_structured_frame_response`).
- Strictly read-only / sidecar: NEVER modifies v4.1.1 canonical truth tables or leaks terminator
  fields into QA readout (`LCE_FROZEN.md` §4.1).
- Provides `compare_representation_topologies()` for apple-to-apple empirical comparison between:
  (A) NL 4-slot centered embeddings,
  (B) Pure Structured Semantic Frame algebraic vectors, and
  (C) Hybrid Structured Frame + Centered NL Residual.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mr_mem.memory.semantic_contracts import EpistemicStatus

from .engine import TrueSpanStore
from .epistemic_classifier import evaluate_stretch_epistemic
from .epistemic_store import SQLiteEpistemicStore, TerminatorSide
from .stretch import Stretch

# ---------------------------------------------------------------------------
# Closed Typed Structural Vocabulary (Zero Domain Entity Nouns)
# ---------------------------------------------------------------------------

MECHANISM_CLASSES: tuple[str, ...] = (
    "PROXY_MONITORING",
    "GUARD_POLICY",
    "STATE_SYNC",
    "THRESHOLD_FILTER",
    "RESOURCE_BOUND",
    "EXTRAPOLATION",
    "DEPENDENCY_CHAIN",
    "EXECUTION_PLAN",
    "GENERIC",
)

SIGNAL_MODALITIES: tuple[str, ...] = (
    "SURFACE_PROXY",
    "DIRECT_TELEMETRY",
    "INDEPENDENT_RECEIPT",
    "HUMAN_CORRECTION",
    "UNTESTED_SPEC",
    "UNKNOWN",
)

RUPTURE_POLARITIES: tuple[str, ...] = (
    "SILENT_DROP",
    "FALSE_POSITIVE",
    "FALSE_NEGATIVE",
    "STALE_DRIFT",
    "OVERFLOW_CLIP",
    "CONTENTION_DEADLOCK",
    "ASSUMPTION_FALSIFIED",
    "UNRESOLVED_GAP",
    "NONE",
)

CAUSAL_PATTERNS: tuple[str, ...] = (
    "PROXY_STATE_DIVERGENCE",
    "LOCAL_OPT_GLOBAL_LOSS",
    "OVER_STRICT_GUARD",
    "UNGUARDED_EXTRAPOLATION",
    "CASCADE_AMPLIFICATION",
    "CORRELATED_FAILURE_DOMAIN",
    "STATE_STALENESS",
    "SILENT_DROP",
    "LINEAR",
)

INTERVENTION_OPERATORS: tuple[str, ...] = (
    "ADD_INDEPENDENT_RECEIPT",
    "SCOPE_OR_RELAX_GUARD",
    "ROLLBACK_OR_PRUNE",
    "RECOMPUTE_UNDER_CONSTRAINT",
    "ISOLATE_FAILURE_DOMAIN",
    "SYNC_OR_INVALIDATE",
    "DEFER_OPEN",
    "NONE",
)

VERIFICATION_STATES: tuple[str, ...] = (
    "EMPIRICALLY_VERIFIED",
    "PROPOSED_UNVERIFIED",
    "FALSIFIED",
    "UNRESOLVED",
)

# Canonical signed relational predicate templates: (id, subj, rel, obj, default_pol, regex)
_PREDICATE_PATTERNS: tuple[tuple[str, str, str, str, int, re.Pattern[str]], ...] = (
    (
        "PROXY_MASKS_STATE",
        "SURFACE_PROXY",
        "MASKS",
        "REAL_STATE",
        1,
        re.compile(r"(?:表层|假活|假阳|错位|背离|遮蔽|看似正常|并非真实|proxy|surface|false\s+positive)", re.I),
    ),
    (
        "SILENT_BYPASSES_CHECK",
        "SILENT_FAILURE",
        "BYPASSES",
        "HEALTH_CHECK",
        1,
        re.compile(r"(?:静默|无报错|漏报|吞掉|未触发|空返回|没收到|断更|silent\s+drop|unnoticed|swallowed)", re.I),
    ),
    (
        "RECEIPT_EXPOSES_DROP",
        "INDEPENDENT_RECEIPT",
        "EXPOSES",
        "SILENT_FAILURE",
        1,
        re.compile(r"(?:独立|回执|对账|复审|外部审计|只读核验|independent\s+(?:receipt|audit)|reconcil)", re.I),
    ),
    (
        "THRESHOLD_CLIPS_VALID",
        "HARD_THRESHOLD",
        "CLIPS",
        "VALID_SIGNAL",
        1,
        re.compile(r"(?:截断|上限|硬编码|越界|一刀切|封顶|饱和|threshold|clip|hard\s+cap|truncat)", re.I),
    ),
    (
        "LOCAL_DEGRADES_GLOBAL",
        "LOCAL_OPTIMIZATION",
        "DEGRADES",
        "GLOBAL_OBJECTIVE",
        1,
        re.compile(r"(?:局部|过拟合|堆砌|以偏概全|资源竞争|打满|过热|强杀|死锁|local\s+gain|contention|deadlock)", re.I),
    ),
    (
        "GUARD_BLOCKS_VALID",
        "STRICT_GUARD",
        "BLOCKS",
        "LEGITIMATE_CASE",
        1,
        re.compile(r"(?:过严|误伤|误拦|越界拦截|白名单|拒答|over[-\s]?strict|false\s+refusal|overblock)", re.I),
    ),
    (
        "STALE_DIVERGES_TRUTH",
        "STALE_STATE",
        "DIVERGES_FROM",
        "CANONICAL_STATE",
        1,
        re.compile(r"(?:滞后|未同步|未清理|残留|陈旧|漂移|不同步|版本冲突|stale|drift|out\s+of\s+sync)", re.I),
    ),
    (
        "SHARED_COUPLES_FAILURE",
        "SHARED_DEPENDENCY",
        "COUPLES",
        "FAILURE_DOMAIN",
        1,
        re.compile(r"(?:共用|连带|宿主级|全局共享|同源|单点故障|牵连|correlated\s+failure|spof|shared\s+host)", re.I),
    ),
    (
        "CASCADE_AMPLIFIES_FAULT",
        "RETRY_OR_LOOP",
        "AMPLIFIES",
        "FAILURE_RATE",
        1,
        re.compile(r"(?:复利|放大|连环|死循环|反复重启|雪崩|cascade|amplif|retry\s+storm|loop)", re.I),
    ),
    (
        "ROLLBACK_CONTAINS_RISK",
        "ROLLBACK_ACTION",
        "CONTAINS",
        "REGRESSION_RISK",
        1,
        re.compile(r"(?:回退|回滚|撤回|停用|隔离|精简|收敛|裁剪|rollback|revert|isolate|prune)", re.I),
    ),
    (
        "ASSUMPTION_REFUTED",
        "PRIOR_ASSUMPTION",
        "REFUTED_BY",
        "EMPIRICAL_CHECK",
        1,
        re.compile(r"(?:证伪|推翻|反证|实测发现|误判|并非|falsif|refut|debunk|empirically\s+disprov)", re.I),
    ),
    (
        "EXTRAPOLATION_DISTORTS",
        "UNBOUNDED_EXTRAPOLATION",
        "DISTORTS",
        "OUT_OF_SAMPLE",
        1,
        re.compile(r"(?:外推|泛化失真|高估|超前假设|未经验证|局部样本|extrapolat|overgeneraliz)", re.I),
    ),
    (
        "PROPOSAL_UNEXECUTED",
        "CHANGE_PROPOSAL",
        "EXECUTED_IN",
        "RUNTIME",
        -1,
        re.compile(r"(?:仍为\s*PROPOSED|尚未落地|尚未实施|未实施|仅(?:为)?提案|草案|not\s+yet\s+implemented|proposal\s+only)", re.I),
    ),
)

_CANONICAL_PREDICATE_KEYS: tuple[str, ...] = tuple(
    f"{s}|{r}|{o}|{p:+d}" for _, s, r, o, p, _ in _PREDICATE_PATTERNS
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SemanticPredicate:
    """Typed relational predicate with explicit signed polarity (`+1` asserted, `-1` negated)."""

    subject_role: str
    relation: str
    object_role: str
    polarity: int = 1

    def signature(self) -> str:
        pol = 1 if self.polarity >= 0 else -1
        return f"{self.subject_role}|{self.relation}|{self.object_role}|{pol:+d}"

    def unsigned_key(self) -> tuple[str, str, str]:
        return (self.subject_role, self.relation, self.object_role)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_role": self.subject_role,
            "relation": self.relation,
            "object_role": self.object_role,
            "polarity": 1 if self.polarity >= 0 else -1,
        }


@dataclass(frozen=True, slots=True)
class StructuredSemanticFrame:
    """Formal domain-agnostic typed semantic frame compiled from a Stretch or SB."""

    frame_id: str
    stretch_id: str
    sb_ids: tuple[str, ...]
    epistemic_stance: EpistemicStatus
    terminator_side: TerminatorSide
    verification_state: str
    mechanism_class: str
    signal_modality: str
    rupture_polarity: str
    causal_pattern: str
    intervention_operator: str
    arc_type: str
    predicates: tuple[SemanticPredicate, ...]
    causal_transitions: tuple[tuple[str, str], ...]
    compile_origin: str = "deterministic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "stretch_id": self.stretch_id,
            "sb_ids": list(self.sb_ids),
            "epistemic_stance": self.epistemic_stance.value,
            "terminator_side": self.terminator_side.value,
            "verification_state": self.verification_state,
            "mechanism_class": self.mechanism_class,
            "signal_modality": self.signal_modality,
            "rupture_polarity": self.rupture_polarity,
            "causal_pattern": self.causal_pattern,
            "intervention_operator": self.intervention_operator,
            "arc_type": self.arc_type,
            "predicates": [p.to_dict() for p in self.predicates],
            "causal_transitions": [list(edge) for edge in self.causal_transitions],
            "compile_origin": self.compile_origin,
        }


@dataclass(frozen=True, slots=True)
class FrameComparisonResult:
    """Factorized structural comparison between two `StructuredSemanticFrame` objects."""

    structural_score: float
    role_sim: float
    predicate_sim: float
    transition_sim: float
    epistemic_compatible: bool
    shared_predicates: tuple[str, ...]
    conflicting_predicates: tuple[str, ...]


# ---------------------------------------------------------------------------
# Deterministic Structured Frame Compiler (Zero-LLM, Slice-1 Epistemic Grounded)
# ---------------------------------------------------------------------------


def _infer_epistemic_and_verification(
    st: Stretch,
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore | None,
    *,
    now: str | None = None,
    as_of: str | None = None,
    joined_text: str = "",
) -> tuple[EpistemicStatus, TerminatorSide, str]:
    if epistemic_store is not None:
        v = evaluate_stretch_epistemic(st, store, epistemic_store, now=now, as_of=as_of)
        if v.retracted_count == v.member_count and v.member_count > 0:
            return EpistemicStatus.COUNTERFACTUAL, TerminatorSide.PAST, "FALSIFIED"
        if v.eligible_as_executed_precedent:
            if v.side is TerminatorSide.DAY and not st.is_closed:
                return EpistemicStatus.PLANNED, TerminatorSide.DAY, "UNRESOLVED"
            return EpistemicStatus.ASSERTED, v.side, "EMPIRICALLY_VERIFIED"
        if v.side is TerminatorSide.DAY or v.open_day_count > 0:
            return EpistemicStatus.PLANNED, TerminatorSide.DAY, "PROPOSED_UNVERIFIED"
        return EpistemicStatus.UNCERTAIN, v.side, "UNRESOLVED"

    if re.search(r"(?:仍为\s*PROPOSED|尚未实施|未实施|未落地|proposal\s+only|not\s+yet\s+implemented)", joined_text, re.I):
        return EpistemicStatus.PLANNED, TerminatorSide.DAY, "PROPOSED_UNVERIFIED"
    if not st.is_closed:
        return EpistemicStatus.PLANNED, TerminatorSide.DAY, "UNRESOLVED"
    return EpistemicStatus.ASSERTED, TerminatorSide.PAST, "EMPIRICALLY_VERIFIED"


def _infer_rupture_polarity(ops: set[str], arc: str, joined: str, verification: str) -> str:
    if "SILENT_DROP" in ops or re.search(r"(?:静默|无报错|漏报|吞掉|空返回|silent\s+drop)", joined, re.I):
        return "SILENT_DROP"
    if "ASYMMETRIC_GUARD" in ops or arc == "OVER_STRICT_GUARD":
        return "FALSE_POSITIVE"
    if "STATE_STALENESS" in ops:
        return "STALE_DRIFT"
    if "THRESHOLD_CLIPPING" in ops:
        return "OVERFLOW_CLIP"
    if "RESOURCE_CONTENTION" in ops:
        return "CONTENTION_DEADLOCK"
    if arc == "ASSUMPTION_FALSIFIED" or re.search(r"(?:证伪|推翻|反证|falsif)", joined, re.I):
        return "ASSUMPTION_FALSIFIED"
    if "PROXY_STATE_DIVERGENCE" in ops:
        return "FALSE_NEGATIVE"
    return "UNRESOLVED_GAP" if verification in ("PROPOSED_UNVERIFIED", "UNRESOLVED") else "NONE"


def _infer_causal_pattern(ops: set[str], arc: str) -> str:
    for tag in ("PROXY_STATE_DIVERGENCE", "CORRELATED_FAILURE_DOMAIN", "CASCADE_AMPLIFICATION"):
        if tag in ops:
            return tag
    if "UNCONDITIONAL_EXTRAPOLATION" in ops:
        return "UNGUARDED_EXTRAPOLATION"
    if "ASYMMETRIC_GUARD" in ops or arc == "OVER_STRICT_GUARD":
        return "OVER_STRICT_GUARD"
    for tag in ("STATE_STALENESS", "SILENT_DROP"):
        if tag in ops:
            return tag
    if arc == "LOCAL_GAIN_GLOBAL_LOSS" or "RESOURCE_CONTENTION" in ops or "THRESHOLD_CLIPPING" in ops:
        return "LOCAL_OPT_GLOBAL_LOSS"
    return "LINEAR"


def _infer_intervention_operator(ops: set[str], joined: str, verification: str) -> str:
    if "INDEPENDENT_RECEIPT_AUDIT" in ops or re.search(r"(?:独立回执|对账|复审|审计|independent\s+(?:receipt|audit))", joined, re.I):
        return "ADD_INDEPENDENT_RECEIPT"
    if "ROLLBACK_PRUNING" in ops or re.search(r"(?:回退|回滚|撤回|裁剪|rollback|prune)", joined, re.I):
        return "ROLLBACK_OR_PRUNE"
    if "CORRELATED_FAILURE_DOMAIN" in ops or re.search(r"(?:隔离|解耦|isolate)", joined, re.I):
        return "ISOLATE_FAILURE_DOMAIN"
    if "ASYMMETRIC_GUARD" in ops or re.search(r"(?:放宽|收窄|精准门禁|scope\s+guard)", joined, re.I):
        return "SCOPE_OR_RELAX_GUARD"
    if "STATE_STALENESS" in ops or re.search(r"(?:同步|失效清理|刷盘|invalidate|sync)", joined, re.I):
        return "SYNC_OR_INVALIDATE"
    if "CONSTRAINT_PRESERVING_RECOMPUTE" in ops or "THRESHOLD_CLIPPING" in ops:
        return "RECOMPUTE_UNDER_CONSTRAINT"
    return "DEFER_OPEN" if verification in ("PROPOSED_UNVERIFIED", "UNRESOLVED") else "NONE"


def _infer_mech_and_signal(
    pattern: str, rupture: str, intervene: str, verification: str
) -> tuple[str, str]:
    if pattern in ("PROXY_STATE_DIVERGENCE", "SILENT_DROP"):
        return "PROXY_MONITORING", ("INDEPENDENT_RECEIPT" if intervene == "ADD_INDEPENDENT_RECEIPT" else "SURFACE_PROXY")
    direct_map = {
        "OVER_STRICT_GUARD": ("GUARD_POLICY", "DIRECT_TELEMETRY"),
        "STATE_STALENESS": ("STATE_SYNC", "DIRECT_TELEMETRY"),
        "UNGUARDED_EXTRAPOLATION": ("EXTRAPOLATION", "HUMAN_CORRECTION"),
        "CORRELATED_FAILURE_DOMAIN": ("DEPENDENCY_CHAIN", "DIRECT_TELEMETRY"),
        "CASCADE_AMPLIFICATION": ("DEPENDENCY_CHAIN", "DIRECT_TELEMETRY"),
    }
    if pattern in direct_map:
        return direct_map[pattern]
    if rupture == "OVERFLOW_CLIP":
        return "THRESHOLD_FILTER", "DIRECT_TELEMETRY"
    if rupture == "CONTENTION_DEADLOCK":
        return "RESOURCE_BOUND", "DIRECT_TELEMETRY"
    if verification == "PROPOSED_UNVERIFIED":
        return "EXECUTION_PLAN", "UNTESTED_SPEC"
    return "GENERIC", "UNKNOWN"


def _infer_roles_from_stretch(
    st: Stretch, joined: str, verification: str
) -> tuple[str, str, str, str, str]:
    ops = set(st.operator_tags)
    arc = (st.arc_type or "NONE").strip().upper()
    rupture = _infer_rupture_polarity(ops, arc, joined, verification)
    pattern = _infer_causal_pattern(ops, arc)
    intervene = _infer_intervention_operator(ops, joined, verification)
    mech, sig = _infer_mech_and_signal(pattern, rupture, intervene, verification)
    return mech, sig, rupture, pattern, intervene


def _extract_predicates(joined: str, verification: str) -> tuple[SemanticPredicate, ...]:
    preds: list[SemanticPredicate] = []
    seen: set[str] = set()
    for _, subj, rel, obj, pol, pat in _PREDICATE_PATTERNS:
        if pat.search(joined):
            p = SemanticPredicate(subj, rel, obj, pol)
            if p.signature() not in seen:
                seen.add(p.signature())
                preds.append(p)
    if verification == "PROPOSED_UNVERIFIED":
        p_un = SemanticPredicate("CHANGE_PROPOSAL", "EXECUTED_IN", "RUNTIME", -1)
        if p_un.signature() not in seen:
            preds.append(p_un)
    return tuple(preds)


def compile_structured_frame_deterministic(
    st: Stretch,
    store: TrueSpanStore,
    *,
    epistemic_store: SQLiteEpistemicStore | None = None,
    now: str | None = None,
    as_of: str | None = None,
) -> StructuredSemanticFrame:
    """Compile one `Stretch` into a formal typed `StructuredSemanticFrame` (0 LLM, 0 domain nouns)."""
    member_txts = [store.block_by_id[m].text for m in st.member_sb_ids if m in store.block_by_id]
    joined = " ".join(
        part for part in (st.slot_expectation, st.slot_rupture, st.slot_diagnosis, st.slot_operator, st.stretch_summary, *member_txts)
        if part
    )
    ep_status, side, verification = _infer_epistemic_and_verification(
        st, store, epistemic_store, now=now, as_of=as_of, joined_text=joined
    )
    mech, sig, rupture, pattern, intervene = _infer_roles_from_stretch(st, joined, verification)
    preds = _extract_predicates(joined, verification)
    transitions = (
        (f"SIG:{sig}", f"RUP:{rupture}"),
        (f"RUP:{rupture}", f"PAT:{pattern}"),
        (f"PAT:{pattern}", f"OP:{intervene}"),
        (f"OP:{intervene}", f"VER:{verification}"),
    )
    fid = "sfr_" + hashlib.sha256(f"{st.stretch_id}|{','.join(st.member_sb_ids)}".encode()).hexdigest()[:16]
    return StructuredSemanticFrame(
        frame_id=fid,
        stretch_id=st.stretch_id,
        sb_ids=tuple(st.member_sb_ids),
        epistemic_stance=ep_status,
        terminator_side=side,
        verification_state=verification,
        mechanism_class=mech,
        signal_modality=sig,
        rupture_polarity=rupture,
        causal_pattern=pattern,
        intervention_operator=intervene,
        arc_type=(st.arc_type or "NONE").strip().upper(),
        predicates=preds,
        causal_transitions=transitions,
        compile_origin="deterministic",
    )


# ---------------------------------------------------------------------------
# LLM-Ready Structured Frame Compiler Contract (Optional Slow-Path Track)
# ---------------------------------------------------------------------------


def build_structured_frame_prompt(st: Stretch, store: TrueSpanStore) -> str:
    """Build a strict closed-vocabulary structured semantic frame prompt (zero domain nouns)."""
    members = [store.block_by_id[m].text[:180] for m in st.member_sb_ids if m in store.block_by_id][:4]
    return (
        "Compile the process stretch into a strict domain-agnostic StructuredSemanticFrame JSON.\n"
        f"Allowed mechanism_class: {list(MECHANISM_CLASSES)}\n"
        f"Allowed signal_modality: {list(SIGNAL_MODALITIES)}\n"
        f"Allowed rupture_polarity: {list(RUPTURE_POLARITIES)}\n"
        f"Allowed causal_pattern: {list(CAUSAL_PATTERNS)}\n"
        f"Allowed intervention_operator: {list(INTERVENTION_OPERATORS)}\n"
        f"Allowed verification_state: {list(VERIFICATION_STATES)}\n"
        'Output JSON: {"mechanism_class":"...","signal_modality":"...","rupture_polarity":"...",'
        '"causal_pattern":"...","intervention_operator":"...","verification_state":"...",'
        '"predicates":[{"subject_role":"...","relation":"...","object_role":"...","polarity":1|-1}]}\n'
        f"Summary: {st.stretch_summary[:220]}\n"
        + "\n".join(f"- {t}" for t in members)
    )


def parse_structured_frame_response(
    raw_text: str,
    st: Stretch,
    store: TrueSpanStore,
    *,
    epistemic_store: SQLiteEpistemicStore | None = None,
) -> StructuredSemanticFrame:
    """Parse LLM JSON into a closed-vocabulary `StructuredSemanticFrame`, failing soft to deterministic."""
    base = compile_structured_frame_deterministic(st, store, epistemic_store=epistemic_store)
    m = re.search(r"\{.*\}", raw_text or "", re.S)
    if not m:
        return base
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return base
    if not isinstance(obj, Mapping):
        return base

    mech = str(obj.get("mechanism_class") or base.mechanism_class).upper()
    sig = str(obj.get("signal_modality") or base.signal_modality).upper()
    rup = str(obj.get("rupture_polarity") or base.rupture_polarity).upper()
    pat = str(obj.get("causal_pattern") or base.causal_pattern).upper()
    op = str(obj.get("intervention_operator") or base.intervention_operator).upper()
    ver = str(obj.get("verification_state") or base.verification_state).upper()

    mech = mech if mech in MECHANISM_CLASSES else base.mechanism_class
    sig = sig if sig in SIGNAL_MODALITIES else base.signal_modality
    rup = rup if rup in RUPTURE_POLARITIES else base.rupture_polarity
    pat = pat if pat in CAUSAL_PATTERNS else base.causal_pattern
    op = op if op in INTERVENTION_OPERATORS else base.intervention_operator
    # Epistemic grounding from Slice 1 cannot be upgraded from PROPOSED_UNVERIFIED by LLM prose
    if base.verification_state in ("PROPOSED_UNVERIFIED", "FALSIFIED"):
        ver = base.verification_state
    elif ver not in VERIFICATION_STATES:
        ver = base.verification_state

    preds: list[SemanticPredicate] = []
    raw_preds = obj.get("predicates")
    if isinstance(raw_preds, list):
        for row in raw_preds[:8]:
            if not isinstance(row, Mapping):
                continue
            sr = re.sub(r"[^A-Z0-9_]", "", str(row.get("subject_role") or "").upper())[:32]
            rl = re.sub(r"[^A-Z0-9_]", "", str(row.get("relation") or "").upper())[:32]
            ob = re.sub(r"[^A-Z0-9_]", "", str(row.get("object_role") or "").upper())[:32]
            pol = -1 if int(row.get("polarity", 1)) < 0 else 1
            if sr and rl and ob:
                preds.append(SemanticPredicate(sr, rl, ob, pol))
    eff_preds = tuple(preds) if preds else base.predicates
    transitions = (
        (f"SIG:{sig}", f"RUP:{rup}"),
        (f"RUP:{rup}", f"PAT:{pat}"),
        (f"PAT:{pat}", f"OP:{op}"),
        (f"OP:{op}", f"VER:{ver}"),
    )
    return StructuredSemanticFrame(
        frame_id=base.frame_id, stretch_id=base.stretch_id, sb_ids=base.sb_ids,
        epistemic_stance=base.epistemic_stance, terminator_side=base.terminator_side,
        verification_state=ver, mechanism_class=mech, signal_modality=sig,
        rupture_polarity=rup, causal_pattern=pat, intervention_operator=op,
        arc_type=base.arc_type, predicates=eff_preds, causal_transitions=transitions,
        compile_origin="llm_structured",
    )


# ---------------------------------------------------------------------------
# Factorized Algebraic Frame Vector & Relational Similarity
# ---------------------------------------------------------------------------


def _build_basis_index() -> dict[str, tuple[int, float]]:
    basis: dict[str, tuple[int, float]] = {}
    idx = 0
    groups: tuple[tuple[str, Sequence[str], float], ...] = (
        ("MECH:", MECHANISM_CLASSES, 1.0),
        ("SIG:", SIGNAL_MODALITIES, 0.8),
        ("RUP:", RUPTURE_POLARITIES, 1.4),
        ("PAT:", CAUSAL_PATTERNS, 1.5),
        ("OP:", INTERVENTION_OPERATORS, 1.4),
        ("VER:", VERIFICATION_STATES, 0.9),
        ("PRED:", _CANONICAL_PREDICATE_KEYS, 1.3),
    )
    for prefix, vocab, weight in groups:
        for tok in vocab:
            basis[f"{prefix}{tok}"] = (idx, weight)
            idx += 1
    return basis


_FRAME_BASIS: dict[str, tuple[int, float]] = _build_basis_index()
_FRAME_VECTOR_DIM: int = len(_FRAME_BASIS)


def encode_frame_vector(frame: StructuredSemanticFrame) -> np.ndarray:
    """Encode a `StructuredSemanticFrame` into a pure domain-invariant L2-normalized algebraic vector."""
    vec = np.zeros(_FRAME_VECTOR_DIM, dtype=np.float32)
    keys = (
        f"MECH:{frame.mechanism_class}",
        f"SIG:{frame.signal_modality}",
        f"RUP:{frame.rupture_polarity}",
        f"PAT:{frame.causal_pattern}",
        f"OP:{frame.intervention_operator}",
        f"VER:{frame.verification_state}",
        *(f"PRED:{p.signature()}" for p in frame.predicates),
    )
    for k in keys:
        slot = _FRAME_BASIS.get(k)
        if slot is not None:
            vec[slot[0]] = float(slot[1])
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-8 else vec


def compare_semantic_frames(
    fa: StructuredSemanticFrame,
    fb: StructuredSemanticFrame,
) -> FrameComparisonResult:
    """Compare two structured semantic frames across typed roles, signed predicates & transitions."""
    non_executed = {"PROPOSED_UNVERIFIED", "FALSIFIED"}
    ep_compat = not (
        (fa.verification_state in non_executed and fb.verification_state == "EMPIRICALLY_VERIFIED")
        or (fb.verification_state in non_executed and fa.verification_state == "EMPIRICALLY_VERIFIED")
    )

    role_pairs = (
        (fa.mechanism_class, fb.mechanism_class, 0.15, "GENERIC"),
        (fa.signal_modality, fb.signal_modality, 0.10, "UNKNOWN"),
        (fa.rupture_polarity, fb.rupture_polarity, 0.25, "NONE"),
        (fa.causal_pattern, fb.causal_pattern, 0.25, "LINEAR"),
        (fa.intervention_operator, fb.intervention_operator, 0.25, "NONE"),
    )
    role_num = sum(w for a, b, w, empty in role_pairs if a == b and a != empty)
    role_den = sum(w for a, b, w, empty in role_pairs if a != empty or b != empty)
    role_sim = (role_num / role_den) if role_den > 0.0 else 0.0

    map_a = {p.unsigned_key(): p.polarity for p in fa.predicates}
    map_b = {p.unsigned_key(): p.polarity for p in fb.predicates}
    all_keys = set(map_a) | set(map_b)
    shared: list[str] = []
    conflicts: list[str] = []
    for k in sorted(all_keys):
        if k in map_a and k in map_b:
            if map_a[k] == map_b[k]:
                shared.append(f"{k[0]}|{k[1]}|{k[2]}|{map_a[k]:+d}")
            else:
                conflicts.append(f"{k[0]}|{k[1]}|{k[2]}")
    pred_sim = max(0.0, (len(shared) - len(conflicts)) / len(all_keys)) if all_keys else 0.0

    ta, tb = set(fa.causal_transitions), set(fb.causal_transitions)
    trans_sim = (len(ta & tb) / len(ta | tb)) if (ta or tb) else 0.0

    raw_score = 0.42 * role_sim + 0.38 * pred_sim + 0.20 * trans_sim
    eff_score = raw_score if ep_compat else (raw_score * 0.25)
    return FrameComparisonResult(
        structural_score=round(float(eff_score), 4),
        role_sim=round(float(role_sim), 4),
        predicate_sim=round(float(pred_sim), 4),
        transition_sim=round(float(trans_sim), 4),
        epistemic_compatible=ep_compat,
        shared_predicates=tuple(shared),
        conflicting_predicates=tuple(conflicts),
    )


# ---------------------------------------------------------------------------
# Empirical Topology Comparison: NL 4-Slot Embeddings vs Structured Frames
# ---------------------------------------------------------------------------


def _center_norm(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    if arr.shape[0] >= 3:
        arr = arr - np.mean(arr, axis=0, keepdims=True)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    return (arr / norms).astype(np.float32)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx < 1e-8 or sy < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _gini(counts: Sequence[int]) -> float:
    vals = sorted(int(c) for c in counts if c >= 0)
    n = len(vals)
    total = sum(vals)
    if n == 0 or total == 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(vals))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def _measure_similarity_topology(
    sim_mat: np.ndarray,
    matter_sim: np.ndarray,
    frames: Sequence[StructuredSemanticFrame],
    stretches: Sequence[Stretch],
    *,
    k: int = 5,
    cross_domain_matter_cap: float = 0.35,
    gold_pairs: Sequence[tuple[str, str]] = (),
    tie_seed: int = 42,
) -> dict[str, Any]:
    """Representation-neutral topological diagnostics with fair seeded tie-breaking."""
    n = len(frames)
    if n < 2:
        return {"count": n, "domain_leakage_pearson": 0.0, "hubness_max_k_occ": 0, "hubness_gini": 0.0}

    rng = np.random.default_rng(tie_seed)
    iu = np.triu_indices(n, k=1)
    s_flat = sim_mat[iu]
    m_flat = matter_sim[iu]
    k_occ: Counter[int] = Counter()
    cross_domain_hits, total_nbrs = 0, 0
    exec_slots, exec_incoming_contam = 0, 0
    non_exec = {"PROPOSED_UNVERIFIED", "FALSIFIED"}
    id_to_idx = {s.stretch_id: i for i, s in enumerate(stretches)}
    nbr_sets: list[set[int]] = []

    for i in range(n):
        row = sim_mat[i].astype(np.float64, copy=True) + rng.uniform(-1e-7, 1e-7, size=n)
        row[i] = -999.0
        eff_k = min(k, n - 1)
        nbrs = [int(x) for x in np.argsort(-row)[:eff_k]]
        nbr_sets.append(set(nbrs))
        sess_i = set(stretches[i].session_ids)
        is_exec_i = frames[i].verification_state == "EMPIRICALLY_VERIFIED"
        for j in nbrs:
            k_occ[j] += 1
            total_nbrs += 1
            if is_exec_i:
                exec_slots += 1
                if frames[j].verification_state in non_exec:
                    exec_incoming_contam += 1
            disjoint_sess = bool(sess_i) and sess_i.isdisjoint(set(stretches[j].session_ids))
            if disjoint_sess and float(matter_sim[i, j]) < cross_domain_matter_cap:
                cross_domain_hits += 1

    gold_hits, gold_eval = 0, 0
    for sa_id, sb_id in gold_pairs:
        ia, ib = id_to_idx.get(sa_id), id_to_idx.get(sb_id)
        if ia is not None and ib is not None and ia != ib:
            gold_eval += 1
            if ib in nbr_sets[ia] or ia in nbr_sets[ib]:
                gold_hits += 1

    occ_vec = [k_occ.get(i, 0) for i in range(n)]
    out: dict[str, Any] = {
        "count": n,
        "off_diag_mean": round(float(np.mean(s_flat)), 4),
        "off_diag_std": round(float(np.std(s_flat)), 4),
        "domain_leakage_pearson": round(_pearson_corr(s_flat, m_flat), 4),
        "hubness_max_k_occ": max(occ_vec, default=0),
        "hubness_gini": round(_gini(occ_vec), 4),
        "cross_domain_neighbor_rate_topk": round(cross_domain_hits / max(total_nbrs, 1), 4),
        "incoming_epistemic_contamination_executed": round(exec_incoming_contam / max(exec_slots, 1), 4),
        "n_unverified_in_pool": sum(1 for f in frames if f.verification_state in non_exec),
    }
    if gold_eval > 0:
        out["external_gold_recall_at_k"] = round(gold_hits / gold_eval, 4)
        out["external_gold_pairs_evaluated"] = gold_eval
    return out


def compare_representation_topologies(
    stretches: Sequence[Stretch],
    store: TrueSpanStore,
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    epistemic_store: SQLiteEpistemicStore | None = None,
    k: int = 5,
    now: str | None = None,
    as_of: str | None = None,
    gold_pairs: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Controlled comparison: (A) Full 4-Slot NL, (A2) NL + Epistemic Gate, (B) Frame Vector, (C) Hybrid."""
    eligible = [s for s in stretches if s.member_sb_ids]
    n = len(eligible)
    if n < 2:
        return {"stretch_count": n, "representations": {}}

    frames = [
        compile_structured_frame_deterministic(s, store, epistemic_store=epistemic_store, now=now, as_of=as_of)
        for s in eligible
    ]
    matter_texts = [
        s.stretch_summary or " ".join(store.block_by_id[m].text for m in s.member_sb_ids if m in store.block_by_id)
        for s in eligible
    ]
    nl_4slot_texts = [
        " ".join(
            p for p in (s.slot_expectation.strip(), s.slot_rupture.strip(), s.slot_diagnosis.strip(), s.slot_operator.strip())
            if p
        ) or matter_texts[i]
        for i, s in enumerate(eligible)
    ]

    v_matter = _center_norm(encode_fn(matter_texts))
    matter_sim = (v_matter @ v_matter.T).astype(np.float32)

    v_nl = _center_norm(encode_fn(nl_4slot_texts))
    nl_sim = (v_nl @ v_nl.T).astype(np.float32)

    v_frame_raw = np.stack([encode_frame_vector(f) for f in frames], axis=0)
    v_frame = _center_norm(v_frame_raw)
    frame_vec_sim = (v_frame @ v_frame.T).astype(np.float32)

    non_exec = {"PROPOSED_UNVERIFIED", "FALSIFIED"}
    nl_gated_sim = nl_sim.copy()
    frame_gated_sim = frame_vec_sim.copy()
    hybrid_sim = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        hybrid_sim[i, i] = 1.0
        for j in range(i + 1, n):
            ep_compat = not (
                (frames[i].verification_state in non_exec and frames[j].verification_state == "EMPIRICALLY_VERIFIED")
                or (frames[j].verification_state in non_exec and frames[i].verification_state == "EMPIRICALLY_VERIFIED")
            )
            if not ep_compat:
                nl_gated_sim[i, j] = nl_gated_sim[j, i] = min(-0.5, float(nl_sim[i, j]) - 1.0)
                frame_gated_sim[i, j] = frame_gated_sim[j, i] = min(-0.5, float(frame_vec_sim[i, j]) - 1.0)
            hs = 0.55 * float(frame_gated_sim[i, j]) + 0.45 * float(nl_gated_sim[i, j])
            hybrid_sim[i, j] = hybrid_sim[j, i] = hs

    return {
        "stretch_count": n,
        "k": k,
        "frame_vector_dim": _FRAME_VECTOR_DIM,
        "verification_distribution": dict(Counter(f.verification_state for f in frames)),
        "causal_pattern_distribution": dict(Counter(f.causal_pattern for f in frames)),
        "representations": {
            "A_nl_4slot_full": _measure_similarity_topology(nl_sim, matter_sim, frames, eligible, k=k, gold_pairs=gold_pairs),
            "A2_nl_4slot_plus_epistemic_gate": _measure_similarity_topology(nl_gated_sim, matter_sim, frames, eligible, k=k, gold_pairs=gold_pairs),
            "B_frame_vector_centered": _measure_similarity_topology(frame_gated_sim, matter_sim, frames, eligible, k=k, gold_pairs=gold_pairs),
            "C_hybrid_frame_plus_nl": _measure_similarity_topology(hybrid_sim, matter_sim, frames, eligible, k=k, gold_pairs=gold_pairs),
        },
        "frames": [f.to_dict() for f in frames],
    }


__all__ = [
    "CAUSAL_PATTERNS",
    "INTERVENTION_OPERATORS",
    "MECHANISM_CLASSES",
    "RUPTURE_POLARITIES",
    "SIGNAL_MODALITIES",
    "VERIFICATION_STATES",
    "FrameComparisonResult",
    "SemanticPredicate",
    "StructuredSemanticFrame",
    "build_structured_frame_prompt",
    "compare_representation_topologies",
    "compare_semantic_frames",
    "compile_structured_frame_deterministic",
    "encode_frame_vector",
    "parse_structured_frame_response",
]
