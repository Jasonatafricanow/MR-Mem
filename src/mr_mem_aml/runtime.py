"""Add/Search pipeline: raw source -> semantic compile -> canonical -> Thread/LCE.

Add (one transaction boundary per stage, replay-safe end to end):

    AMLSourceStore (immutable raw)            idempotent by request_id
      -> SemanticCompiler (one model call)    journaled; a retry reuses it
      -> canonical admission                  idempotent by semantic identity
      -> dense projection (optional)          rebuildable index
      -> Thread maintenance + Path A          stateless rescan (Mind-Runtime)
      -> first-appearance commits             idempotent by processing input

HTTP 200 is returned only after the request is persisted and searchable.
A failed model or LCE step never rolls back canonical Memory; the request is
left resumable and the caller gets a retryable error.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import cache, partial
from pathlib import Path

from mr_mem import MemoryCore, MemoryLifecycle, SemanticMemoryCandidate
from mr_mem.contracts import Scope
from mr_mem.integrations.path_a_read import PathAReader, RawHit
from mr_mem.memory.providers.bm25 import BM25RetrievalProvider
from mr_mem.memory.providers.bm25 import entity_tokens as _entity_tokens
from mr_mem.memory.providers.hybrid import (
    HybridRRFProvider,
    HyDEAugmentedProvider,
    HyDEFallbackProvider,
    PromptHyDEExpander,
    RetrievalArm,
)
from mr_mem.memory.retrieval import (
    MemoryRetrievalQuery,
    MemoryRetrievalService,
    RetrievedMemoryCandidate,
)
from mr_mem_aml.compiler import (
    PROMPT_VERSION,
    CommandBackend,
    CompileError,
    CompileRejectedError,
    CompileTransportError,
    OpenAICompatibleBackend,
    SemanticCompiler,
    blocks_from_json,
    blocks_to_json,
    carried_stretches,
    has_natural_breakpoint,
)
from mr_mem_aml.config import POLICY_PROFILES, RuntimeConfig
from mr_mem_aml.moves import allows_settlement, is_noise
from mr_mem_aml.raw_arm import lexical_tokens
from mr_mem_aml.redaction import sanitize_log_text, scrub_ingest_text
from mr_mem_aml.source_store import AmlSourceStore, RequestConflict, user_scope

log = logging.getLogger("mr_mem_aml")
# earlier steps shown to step 1 as candidates for its links (design 4.6): this session's
# recent ones, those in progress, and each of the person's messages' nearest ones
MAX_CANDIDATES = 60
ORIGIN = "mr-mem-aml"


def _rank_entity_lexical(
    queries: list[str] | tuple[str, ...],
    candidate_ids: list[str] | tuple[str, ...],
    candidate_texts: dict[str, str],
) -> list[str]:
    """Rank candidates by inverse document frequency sum over shared _entity_tokens."""
    if not queries or not candidate_ids:
        return []
    q_tokens = {t for q in queries if q for t in _entity_tokens(q)}
    if not q_tokens:
        return []
    cand_toks = {b: set(_entity_tokens(candidate_texts[b])) for b in candidate_ids}
    df: dict[str, int] = {}
    for toks in cand_toks.values():
        for tok in toks:
            df[tok] = df.get(tok, 0) + 1
    scored: list[tuple[float, int, int, str]] = []
    for idx, b in enumerate(candidate_ids):
        shared = q_tokens & cand_toks[b]
        if shared:
            idf_sum = sum(1.0 / df[tok] for tok in shared if df.get(tok))
            scored.append((-idf_sum, -len(shared), idx, b))
    scored.sort()
    return [b for _, _, _, b in scored]


class RetryableError(RuntimeError):
    """The request is persisted but not yet searchable; retry the same request."""


class InvalidRequest(ValueError):
    pass


class ConflictingReplay(InvalidRequest):
    """Same request_id, different payload: permanent, never worth retrying."""


class CompileFailed(RetryableError):
    """The model call failed; raw text is stored and the request can be retried."""


class CompileTransient(CompileFailed):
    """A transient transport failure (429/5xx/timeout): surfaced as 503, never swallowed."""


def _deferrable(exc: BaseException) -> bool:
    """A refusal or exhausted format retries: retrying the same window now would loop."""
    return isinstance(exc, CompileRejectedError) or "invalid compiler output" in str(exc)


@dataclass(frozen=True)
class AddJob:
    request: dict
    messages: tuple
    context: tuple
    known_lines: tuple
    compiled: str | None = None
    # compile window (design 4.7): (window_id, seqs of its messages, carry allowed)
    window: tuple | None = None
    archive: bool = False
    # backfill of a deferred window: step 2 sees only what was said before the window
    backfill: bool = False
    # one episode (a session or a stretch of it after a long pause) compiled beside others:
    # its step 2 carries on only a stretch of its own session
    parallel: bool = False


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


def _privacy_flags(privacy: dict | None) -> tuple[str, bool, bool, bool]:
    if not privacy:
        return ("off", False, False, False)
    return (
        str(privacy.get("ingest_mode", "off")),
        bool(privacy.get("reject_on_secret", False)),
        bool(privacy.get("cloud_redact_credentials", True)),
        bool(privacy.get("cloud_redact_pii", False)),
    )


def build_backend(spec: dict, *, privacy: dict | None = None):
    if spec["type"] == "command":
        return CommandBackend(
            spec["argv"],
            timeout=spec.get("timeout", 600),
            stream_json=spec.get("stream_json", False),
            env=spec.get("env"),
        )
    _, _, cloud_creds, cloud_pii = _privacy_flags(privacy)
    return OpenAICompatibleBackend(
        base_url=spec["base_url"],
        model=spec["model"],
        api_key_env=spec.get("api_key_env"),
        timeout=spec.get("timeout", 600),
        json_mode=spec.get("json_mode", False),
        max_tokens=spec.get("max_tokens"),
        temperature=spec.get("temperature", 0),
        headers=spec.get("headers"),
        extra_body=spec.get("extra_body"),
        trust_zone=spec.get("trust_zone"),
        redact_credentials=cloud_creds,
        redact_pii=cloud_pii,
    )


def build_embedding(spec: dict | None, *, privacy: dict | None = None):
    """``null`` (BM25 only), ``fastembed`` (local ONNX, e.g. BAAI/bge-small-en-v1.5),
    ``openai`` (any OpenAI-compatible /embeddings: OpenAI, SiliconFlow bge, TEI,
    Ollama, vLLM, ...), or ``gemini``."""
    if not spec:
        return None
    from mr_mem_aml.embedding import (
        GeminiEmbedding,
        OpenAICompatibleEmbedding,
        open_fastembed,
    )

    _, _, cloud_creds, cloud_pii = _privacy_flags(privacy)
    kind = spec["type"]
    if kind == "fastembed":
        return open_fastembed(
            model=spec["model"],
            dimension=spec["dimension"],
            model_dir=spec["model_dir"],
        )
    if kind == "gemini":
        return GeminiEmbedding(
            model=spec["model"],
            dimension=spec["dimension"],
            api_key_env=spec.get("api_key_env", "GEMINI_API_KEY"),
            trust_zone=spec.get("trust_zone"),
            redact_credentials=cloud_creds,
            redact_pii=cloud_pii,
        )
    if kind == "openai":
        return OpenAICompatibleEmbedding(
            base_url=spec["base_url"],
            model=spec["model"],
            dimension=spec["dimension"],
            api_key_env=spec.get("api_key_env"),
            send_dimensions=spec.get("send_dimensions", False),
            headers=spec.get("headers"),
            cache_path=spec.get("cache_path"),
            batch=spec.get("batch", 10),
            workers=spec.get("workers", 4),
            trust_zone=spec.get("trust_zone"),
            redact_credentials=cloud_creds,
            redact_pii=cloud_pii,
        )
    if kind == "ark":
        from mr_mem_aml.embedding import ArkEmbedding

        return ArkEmbedding(
            model=spec["model"],
            dimension=spec["dimension"],
            cache_path=spec["cache_path"],
            base_url=spec.get("base_url"),
            requests_per_second=spec.get("requests_per_second", 4.0),
            trust_zone=spec.get("trust_zone"),
            redact_credentials=cloud_creds,
            redact_pii=cloud_pii,
        )
    raise ValueError("embedding.type must be fastembed, openai, gemini or ark")


def _text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal: keep ordered text parts only
        parts = [
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "\n".join(part for part in parts if part)
    raise InvalidRequest("message content must be a string or a list of parts")


def validate_add(payload: object, *, privacy: dict | None = None) -> dict:
    if not isinstance(payload, dict):
        raise InvalidRequest("JSON object required")
    for name in ("request_id", "user_id", "session_id"):
        if not isinstance(payload.get(name), str) or not payload[name].strip():
            raise InvalidRequest(f"{name} must be a nonempty string")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise InvalidRequest("messages must be a nonempty list")
    ingest_mode, reject_on_secret, _, _ = _privacy_flags(privacy)
    clean = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise InvalidRequest("each message needs a role")
        text = _text_content(message.get("content"))
        if ingest_mode != "off" or reject_on_secret:
            text = scrub_ingest_text(
                text, mode=ingest_mode, reject_on_secret=reject_on_secret
            )
        item = {"role": message["role"], "content": text}
        if message.get("timestamp") is not None:
            if isinstance(message["timestamp"], bool) or not isinstance(
                message["timestamp"], (int, float)
            ):
                raise InvalidRequest("timestamp must be Unix milliseconds")
            item["timestamp"] = message["timestamp"]
        if message.get("speaker") is not None:
            if not isinstance(message["speaker"], str):
                raise InvalidRequest("speaker must be a string")
            from mr_mem_aml.source_store import named_speaker

            spk = named_speaker(message["speaker"])
            if spk:
                item["speaker"] = spk
        clean.append(item)
    return {
        "request_id": payload["request_id"],
        "user_id": payload["user_id"],
        "session_id": payload["session_id"],
        "messages": clean,
    }


def _parse_as_of(value: object) -> datetime:
    """Parse ``as_of`` search parameter into an aware UTC datetime.

    Accepts an ISO-8601 string with explicit timezone (or ``Z``) or Unix milliseconds (int/float).
    Raises ``InvalidRequest`` on missing timezone, wrong type, or malformed timestamp.
    """
    if isinstance(value, bool):
        raise InvalidRequest("as_of must be an ISO-8601 string with timezone or Unix milliseconds")
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise InvalidRequest("as_of must be a nonempty ISO-8601 string with timezone")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise InvalidRequest("as_of must be a valid ISO-8601 timestamp") from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise InvalidRequest("as_of must include timezone")
        return dt.astimezone(UTC)
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise InvalidRequest("as_of must be finite Unix milliseconds")
        try:
            return datetime.fromtimestamp(value / 1000.0, tz=UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise InvalidRequest("as_of timestamp out of range") from exc
    raise InvalidRequest("as_of must be an ISO-8601 string with timezone or Unix milliseconds")


def _echo(request: dict) -> dict:
    """AML Add contract: success=true plus the three identifiers echoed exactly."""
    return {
        "success": True,
        "request_id": request["request_id"],
        "user_id": request["user_id"],
        "session_id": request["session_id"],
    }


class MemoryRuntime:
    """Single-writer composition; one instance per data directory."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        compiler: SemanticCompiler | None = None,
        clock: object | None = None,
    ):
        self.config = config
        self._clock = clock if clock is not None else _SystemClock()
        data = Path(config.data_dir)
        existed = data.exists()
        data.mkdir(parents=True, exist_ok=True)
        if not existed and os.name != "nt":
            os.chmod(data, 0o700)
        self.canonical_path = data / "memory.sqlite"
        self.core = MemoryCore(self.canonical_path)
        self.source = AmlSourceStore(data / "aml_source.sqlite")
        self.backend = (
            None
            if compiler is not None
            else build_backend(config.compiler, privacy=config.privacy)
        )
        self.compiler = compiler or SemanticCompiler(
            self.backend,
            scene=config.scene,
            assistant_head=(config.compile_input or {}).get("assistant_head", 0),
            agent_steps=bool((config.compile_input or {}).get("agent_steps", True)),
            allow_interleaved=bool((config.compile_input or {}).get("allow_interleaved", False)),
            # on by default in the chat scene, whose step 1 writes them
            blocks=bool((config.compile_input or {}).get("blocks", config.scene == "chat")),
            tz_minutes=config.tz_minutes,
        )
        self._trees: dict[str, object] = {}
        self.tree_failures: list[str] = []
        self.embedding = build_embedding(config.embedding, privacy=config.privacy)
        self.index = None
        if self.embedding is not None:
            from mr_mem.memory.providers.qdrant import open_qdrant_index

            self.index = open_qdrant_index(
                index_root=data / "index",
                canonical_path=self.canonical_path,
                namespace="aml",
                embedding=self.embedding,
                create=True,
            )
            self.core.canonical.projection_queue().register_projection_target(self.index.target)
        self._language: dict[str, str] = {}  # decided once per user
        self._keys_cache: dict[str, frozenset] = {}  # memory id -> its source messages' keys
        self._fork_cache: dict[str, frozenset] = {}  # memory id -> the keys fork copies use
        self._at_cache: dict[str, datetime] = {}  # memory id -> when its words were first said
        self._bm25: tuple[int, BM25RetrievalProvider] | None = None
        self._generation = 0
        self._user_generation: dict[str, int] = {}
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._pathb_cache: dict[tuple, tuple[object, dict[str, int]]] = {}
        self.compile_rejected = 0
        self._hyde = None  # the HyDE expander, built on first use
        from mr_mem_aml.decision import DecisionBypass

        # the readout-time bypass (decision.py): RuntimeHost.search calls it off the owner thread
        self.decision = (
            DecisionBypass(config.decision, privacy=config.privacy) if config.decision else None
        )
        self.compile_failed_kept_raw = (
            0  # compiles that failed after retries; their raw stays searchable
        )
        # compile_window.max_chars_per_user: users past it, and their windows kept raw only
        self._capped: set[str] = set()
        self._capped_windows: set[str] = set()
        self._copy_windows: set[str] = set()  # windows of a fork's repeated messages
        self.compile_copies = 0
        self.compile_capped = 0
        self.window_failures = 0
        self.windows_deferred = 0
        self.stretch_calls = 0
        self.stretch_skipped_no_bp = 0
        # upward link raw record -> Blocks compiled from it
        self._blocks_by_record: dict[str, list[str]] = {}
        self._standing: dict[
            object, list[str]
        ] = {}  # scope -> standing instructions and preferences
        # downward link Block -> {raw record: the paragraphs it points to} where it points to a part
        self._spans: dict[str, dict[str, tuple[int, ...]]] = {}
        # Block -> {"own": {record: items | None}, "parts": [...]}: what its turns and each part
        # point to
        self._pointers: dict[str, dict] = {}
        # design 5.5: a message that is one piece keeps its unit, its SBs are these; a message
        # cut into pieces has its units replaced by them (RawUnit.blocks)
        self._whole_owners: dict[str, tuple[str, ...]] = {}
        self._pieced: set[str] = set()
        self.raw = None
        for memory in self.core.canonical.load_all():
            self._link_blocks(memory)
        if config.raw_base:
            from mr_mem_aml.raw_arm import RawArm, units_for

            self.raw = RawArm(self.embedding)
            for rid, messages in self.source.all_request_messages().items():
                self.raw.add(units_for(rid, messages, config.raw_split))
            self._index_pieces(list(self._blocks_by_record))

    def raw_record(self, unit_id: str) -> str | None:
        """Source record (message) of a raw hit, for evaluation mapping."""
        unit = None if self.raw is None else self.raw.unit(unit_id)
        return None if unit is None else unit.record_id

    def tree_report(self) -> list[dict]:
        """Tree engine: every user's Lines (nested, each step with its side of the
        terminator at the user's latest message time), matters and lone Blocks."""
        cutoff = datetime(9999, 1, 1, tzinfo=UTC)
        out = []
        by_user: dict[str, list] = {}
        for ms in self.source.all_request_messages().values():
            for m in ms:
                by_user.setdefault(m.user_id, []).append(m)
        for user_id in sorted(by_user):
            scope = user_scope(user_id)
            tree = self.tree_for(scope)
            now = max(m.occurred_at for m in by_user[user_id])

            def text(node_id, tree=tree):
                state = tree.view.state_for_node_at_cutoff(node_id, cutoff=cutoff)
                return "" if state is None else state.content

            def nest(node_id, seen, tree=tree, now=now):
                seen.add(node_id)
                return {
                    "step": text(node_id),
                    "side": tree.side(node_id, now),
                    "then": [
                        nest(child, seen)
                        for child in tree.lines.children_at(node_id, cutoff)
                        if child not in seen
                    ],
                }

            lines, on_lines = [], set()
            for line in tree.lines.list_lines():
                nodes = tree.view.visible_node_ids(line.line_id, cutoff=cutoff)
                on_lines.update(tree.lines.get_node(n).block_id for n in nodes)
                roots = [n for n in nodes if not tree.lines.parents_at(n, cutoff)]
                seen: set[str] = set()
                lines.append(
                    {
                        "line_id": line.line_id,
                        "steps": len(nodes),
                        "tree": [nest(r, seen) for r in roots],
                    }
                )
            matters = [
                {
                    "thread_id": t.thread_id,
                    "anchor_node_id": t.anchor_node_id,
                    "summary": t.working_summary,
                    "latest": None if t.anchor_node_id is None else text(t.anchor_node_id),
                }
                for t in self.core.products.list_threads(scope)
            ]
            all_scope_mems = [m for m in self.core.canonical.load_all() if m.scope == scope]
            lone = [m.content for m in all_scope_mems if m.memory_id not in on_lines]
            logic_blocks = sum(1 for m in all_scope_mems if dict(m.attributes).get("logic"))
            out.append(
                {
                    "user_id": user_id,
                    "now": now.isoformat(),
                    "lines": lines,
                    "threads": matters,
                    "lone_blocks": lone,
                    "logic_blocks": logic_blocks,
                    "relations_refused": list(self.tree_failures),
                    "stretch_calls": self.stretch_calls,
                    "stretch_skipped_no_bp": self.stretch_skipped_no_bp,
                }
            )
        return out

    def _bump_generation(self, user_id: str | None = None) -> None:
        self._generation += 1
        if user_id is not None:
            self._user_generation[user_id] = self._user_generation.get(user_id, 0) + 1
            for k in [k for k in self._pathb_cache if k[0] == user_id]:
                del self._pathb_cache[k]

    def _evidence_time(self, memory):
        """Newest message time the source actually gave for this Block, else None."""
        times = [
            ref.occurred_at
            for ref in memory.provenance.source_refs
            if self.source.time_given(ref.record_id)
        ]
        return max(times) if times else None

    def _said_source_time(self, memory):
        """Earliest message time the source actually gave for this Block, else None."""
        times = [
            ref.occurred_at
            for ref in memory.provenance.source_refs
            if self.source.time_given(ref.record_id)
        ]
        return min(times) if times else None

    def _link_blocks(self, memory) -> None:
        for ref in memory.provenance.source_refs:
            linked = self._blocks_by_record.setdefault(ref.record_id, [])
            if memory.memory_id not in linked:
                linked.append(memory.memory_id)
        standing = self._standing.setdefault(memory.scope, [])
        if ("standing", "true") in memory.attributes and memory.memory_id not in standing:
            standing.append(memory.memory_id)
        pointers = dict(memory.attributes).get("pointers")
        if pointers:
            self._pointers[memory.memory_id] = json.loads(pointers)
        spans = dict(memory.attributes).get("spans")
        if spans:
            self._spans[memory.memory_id] = {
                r: tuple(tuple(x) if isinstance(x, list) else x for x in p)
                for r, p in json.loads(spans).items()
            }

    def _index_pieces(self, records) -> None:
        """Design 5.5 (user 11-13): cutting the SBs cuts the raw text. A compiled message is
        indexed by the pieces its SBs point to, each piece knowing its SBs, so a hit brings its
        SB by lookup (and an SB its pieces): no choosing among the SBs of a message. A message
        its SBs all take whole keeps its unit; what no SB points to stays searchable, ownerless."""
        if self.raw is None or not self.config.raw_pieces:
            return
        from mr_mem_aml import line_read
        from mr_mem_aml.moves import _without
        from mr_mem_aml.raw_arm import RawUnit, reply_parts, split_content

        units = []
        for record in dict.fromkeys(records):
            m = self.source.message_by_record(record)
            blocks = [
                b
                for b in self._blocks_by_record.get(record, ())
                if self.core.canonical.get(b) is not None
            ]
            if m is None or not blocks:
                continue
            def _coalesce(intervals) -> tuple[tuple[int, int], ...]:
                merged: list[tuple[int, int]] = []
                for a, b_ in sorted(tuple(x) for x in intervals):
                    if merged and a <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], b_))
                    else:
                        merged.append((a, b_))
                return tuple(merged)

            pieces: dict[tuple | None, list[str]] = {}
            for b in blocks:
                ptr = self._pointers.get(b) or {}
                got, whole, seen = [], False, False
                for d in [ptr.get("own") or {}, ptr.get("pasted") or {}, *(ptr.get("parts") or ())]:
                    if record in d:
                        seen = True
                        if d[record] is None:
                            whole = True
                        else:
                            got += [tuple(x) for x in d[record]]
                if seen and not whole and not got:
                    # Guard B: shared unscoped multi-paragraph reply is not exclusive to this sub-SB
                    continue
                spans = (
                    _coalesce(got)
                    if ptr.get("chars") and seen and got and not whole
                    else None
                )
                pieces.setdefault(spans, []).append(b)
            if not pieces:
                pieces[None] = []  # searchable raw evidence with no owning SB
            if record in self._pieced:
                self.raw.remove_record(record)
                self._pieced.discard(record)
                raw_label = m.speaker or ("User" if m.role == "user" else "Assistant")
                units += [
                    RawUnit(f"raw:{record}:{k}", m.user_id, piece, record, m.occurred_at)
                    for k, piece in enumerate(split_content(f"{raw_label}: {m.content}"))
                ]
            # a long reply is indexed by its paragraphs, still under its SBs: a hit is then the
            # paragraphs the question is on, which is all of the assistant's words the readout gives
            reply = (
                {
                    spans: reply_parts(m.content, [(0, len(m.content))] if spans is None else spans)
                    for spans in pieces
                }
                if m.role != "user"
                else {}
            )
            if set(pieces) == {None} and len(reply.get(None, ())) < 2:
                self._whole_owners[record] = tuple(pieces[None])
                continue
            self._whole_owners.pop(record, None)
            self.raw.remove_record(record)
            units = [u for u in units if u.record_id != record]
            self._pieced.add(record)
            label = m.speaker or ("User" if m.role == "user" else "Assistant")
            taken = [s for spans in pieces if spans is not None for s in spans]
            if None not in pieces:  # what no SB points to: still raw evidence, with no SB
                left = _without([[0, len(m.content)]], [list(s) for s in taken], m.content)
                if left:
                    pieces[tuple(tuple(x) for x in left)] = []
            for k, (spans, owners) in enumerate(pieces.items()):
                parts = reply.get(spans) or ()
                for n, part in enumerate(parts if len(parts) > 1 else [spans]):
                    text = m.content if part is None else line_read.cut_chars(m.content, part)
                    for j, piece in enumerate(split_content(f"{label}: {text}")):
                        units.append(
                            RawUnit(
                                f"piece:{record}:{k}:{n}.{j}" if len(parts) > 1
                                else f"piece:{record}:{k}:{j}",
                                m.user_id,
                                piece,
                                record,
                                m.occurred_at,
                                blocks=tuple(owners),
                                spans=part,
                            )
                        )
        if units:
            self.raw.add(units)

    def _owners(self, unit) -> list[str]:
        """The SBs a raw hit belongs to, by the index."""
        blocks = unit.blocks if unit.unit_id.startswith("piece:") else self._whole_owners.get(
            unit.record_id, ()
        )
        return [
            b
            for b in blocks
            if (m := self.core.canonical.get(b)) is not None
            and m.lifecycle is MemoryLifecycle.ACTIVE
        ]

    def _pasted(self, record: str) -> list:
        """Where the pasted text sits in a message, as its SBs' compile said."""
        out = []
        for b in self._blocks_by_record.get(record, ()):
            got = ((self._pointers.get(b) or {}).get("pasted") or {}).get(record)
            if got:
                out += [tuple(x) for x in got]
        return out

    def _embed_cached(self, text: str) -> tuple[float, ...]:
        """Projection texts are re-ranked per query; embed each text once."""
        vector = self._vectors.get(text)
        if vector is None:
            assert self.embedding is not None
            vector = tuple(self.embedding.embed(text))
            if len(self._vectors) > 50_000:
                self._vectors.clear()
            self._vectors[text] = vector
        return vector

    def _embed_texts(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Any thread: vectors of texts (the store is not touched)."""
        assert self.embedding is not None
        if hasattr(self.embedding, "embed_many"):
            return [tuple(v) for v in self.embedding.embed_many(list(texts))]
        return [tuple(self.embedding.embed(t)) for t in texts]

    def tree_for(self, scope: Scope):
        """The Line tree (Thread + Path A) of one Scope."""
        key = scope.user_id or ""
        if key not in self._trees:
            from mr_mem.lce.path_a import PathATree

            self._trees[key] = PathATree(
                Path(self.config.data_dir) / "lce_tree",
                scope,
                canonical=self.core.canonical,
                products=self.core.products,
                fingerprint=self.compiler.version,
                evidence_time=self._evidence_time,
                said_time=self._said_source_time,
                tz_minutes=self.config.tz_minutes,
            )
        return self._trees[key]

    def close(self) -> None:
        for tree in self._trees.values():
            tree.close()
        if self.index is not None:
            self.index.close()
        self.source.close()
        self.core.close()

    def purge(
        self,
        user_id: str,
        *,
        session_id: str | None = None,
        record_ids: list[str] | None = None,
    ) -> dict:
        """Six-layer physical cascade purge with Support-Delta for multi-source SBs."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise InvalidRequest("session_id must be a nonempty string when provided")
        if record_ids is not None:
            if not isinstance(record_ids, list) or any(
                not isinstance(r, str) or not r.strip() for r in record_ids
            ):
                raise InvalidRequest("record_ids must be a list of nonempty strings when provided")

        whole_user = session_id is None and not record_ids
        scope = user_scope(user_id)
        target_records = self.source.select_records_for_purge(
            user_id, session_id=session_id, record_ids=record_ids
        )

        # Support-Delta: classify scope memories into dead vs trimmed vs untouched.
        all_scope_mems = [m for m in self.core.canonical.load_all() if m.scope == scope]
        dead_memory_ids: set[str] = set()
        trimmed_updates: list[tuple[object, set[str]]] = []

        def _prune_pointer_dict(ptr: dict, gone: set[str]) -> dict:
            out = dict(ptr)
            for key in ("own", "pasted"):
                val = out.get(key)
                if isinstance(val, dict):
                    out[key] = {r: v for r, v in val.items() if r not in gone}
            parts = out.get("parts")
            if isinstance(parts, list):
                new_parts = []
                for part in parts:
                    if isinstance(part, dict):
                        pruned = {r: v for r, v in part.items() if r not in gone}
                        if pruned:
                            new_parts.append(pruned)
                    else:
                        new_parts.append(part)
                out["parts"] = new_parts
            return out

        for mem in all_scope_mems:
            if whole_user:
                dead_memory_ids.add(mem.memory_id)
                continue
            refs = mem.provenance.source_refs
            if not refs:
                continue
            hit_refs = [r for r in refs if r.record_id in target_records]
            if not hit_refs:
                continue
            remaining_refs = tuple(r for r in refs if r.record_id not in target_records)
            if not remaining_refs:
                dead_memory_ids.add(mem.memory_id)
                continue
            new_attrs: list[tuple[str, str]] = []
            for k, v in mem.attributes:
                if k == "pointers":
                    try:
                        pruned_ptr = _prune_pointer_dict(json.loads(v), target_records)
                        v = json.dumps(pruned_ptr, ensure_ascii=False, sort_keys=True)
                    except Exception:  # noqa: BLE001
                        pass
                elif k == "spans":
                    try:
                        pruned_sp = {
                            r: p for r, p in json.loads(v).items() if r not in target_records
                        }
                        v = json.dumps(pruned_sp, ensure_ascii=False, sort_keys=True)
                    except Exception:  # noqa: BLE001
                        pass
                new_attrs.append((k, v))
            trimmed_mem = replace(
                mem,
                provenance=replace(mem.provenance, source_refs=remaining_refs),
                attributes=tuple(new_attrs),
            )
            removed_source_keys = {r.source_key for r in hit_refs}
            trimmed_updates.append((trimmed_mem, removed_source_keys))

        # Layer 2 (LCE tree): compute deleted nodes before updating product threads.
        dead_node_ids: set[str] = set()
        if whole_user:
            tree = self._trees.pop(user_id, None)
            if tree is not None:
                tree.close()
            from mr_mem.lce.path_a import scope_root as lce_scope_root

            sroot = lce_scope_root(Path(self.config.data_dir) / "lce_tree", scope)
            if sroot.exists():
                shutil.rmtree(sroot, ignore_errors=True)
        elif dead_memory_ids or target_records:
            from mr_mem.lce.path_a import scope_root as lce_scope_root

            sroot = lce_scope_root(Path(self.config.data_dir) / "lce_tree", scope)
            if user_id in self._trees or sroot.exists():
                tree = self.tree_for(scope)
                dead_node_ids, _ = tree.purge_memories(
                    dead_memory_ids, record_ids=target_records
                )

        # Layer 1 (memory.sqlite): products first (separate sqlite conn), then canonical.
        if dead_memory_ids or dead_node_ids:
            self.core.products.purge_memories(
                scope, dead_memory_ids, dead_node_ids=dead_node_ids
            )
        if dead_memory_ids or trimmed_updates or whole_user:
            self.core.canonical.purge_memories(
                scope,
                dead_memory_ids,
                trimmed_memories=trimmed_updates,
                whole_user=whole_user,
            )

        # Layer 3 (aml_source.sqlite): erase messages, empty requests, overlapping windows,
        # dead thread memberships, and checkpoint WAL with TRUNCATE.
        if target_records or dead_memory_ids or whole_user:
            self.source.purge(
                user_id,
                record_ids=target_records,
                dead_memory_ids=dead_memory_ids,
                whole_user=whole_user,
            )

        # Layer 4 (QdrantIndex): physically delete dead points from memory & memory_logic.
        if self.index is not None and dead_memory_ids:
            self.index.delete_memories(scope, dead_memory_ids)

        # Layer 5 (in-memory state & retrieval caches):
        if self.raw is not None and target_records:
            self.raw.remove_records(target_records)
        for rec in target_records:
            self._blocks_by_record.pop(rec, None)
            self._whole_owners.pop(rec, None)
            self._pieced.discard(rec)
        if dead_memory_ids:
            for rec in list(self._blocks_by_record):
                kept = [m for m in self._blocks_by_record[rec] if m not in dead_memory_ids]
                if kept:
                    self._blocks_by_record[rec] = kept
                else:
                    del self._blocks_by_record[rec]
            for rec in list(self._whole_owners):
                kept_t = tuple(m for m in self._whole_owners[rec] if m not in dead_memory_ids)
                if kept_t:
                    self._whole_owners[rec] = kept_t
                else:
                    del self._whole_owners[rec]
            for mid in dead_memory_ids:
                self._pointers.pop(mid, None)
                self._spans.pop(mid, None)
                self._keys_cache.pop(mid, None)
                self._fork_cache.pop(mid, None)
                self._at_cache.pop(mid, None)
            if scope in self._standing:
                kept_s = [m for m in self._standing[scope] if m not in dead_memory_ids]
                if kept_s:
                    self._standing[scope] = kept_s
                else:
                    del self._standing[scope]
        for trimmed_mem, _ in trimmed_updates:
            mid = trimmed_mem.memory_id
            if mid in self._pointers:
                self._pointers[mid] = _prune_pointer_dict(self._pointers[mid], target_records)
            if mid in self._spans:
                self._spans[mid] = {
                    r: p for r, p in self._spans[mid].items() if r not in target_records
                }
            self._keys_cache.pop(mid, None)
            self._fork_cache.pop(mid, None)
            self._at_cache.pop(mid, None)
        if whole_user:
            self._standing.pop(scope, None)
            self._language.pop(user_id, None)
            self._capped.discard(user_id)
        self._bm25 = None
        self._pathb_cache.clear()
        self._bump_generation(user_id)

        return {
            "status": "ok",
            "user_id": user_id,
            "purged_records": len(target_records),
            "purged_memories": len(dead_memory_ids),
            "trimmed_memories": len(trimmed_updates),
        }

    # -- composition ----------------------------------------------------

    def _retrieval(self) -> MemoryRetrievalService:
        if self._bm25 is None or self._bm25[0] != self._generation:
            self._bm25 = (self._generation, BM25RetrievalProvider(self.core.load_all()))
        provider = self._bm25[1]
        if self.index is not None:
            provider = HybridRRFProvider(
                (
                    RetrievalArm("bm25", provider),
                    RetrievalArm("dense", self.index.retrieval()),
                )
            )
        if self.config.hyde != "off":
            backend = (
                build_backend(self.config.hyde_backend, privacy=self.config.privacy)
                if self.config.hyde_backend
                else self.backend
            )
            if backend is None:
                raise ValueError("HyDE needs a configured completion backend")
            expander = PromptHyDEExpander(backend.complete)
            provider = (
                HyDEFallbackProvider(provider, expander)
                if self.config.hyde == "fallback"
                else HyDEAugmentedProvider(provider, expander)
            )
        return MemoryRetrievalService(store=self.core.canonical, provider=provider)

    def _as_of_retrieval(
        self, scope: Scope, allowed_ids: set[str]
    ) -> MemoryRetrievalService:
        """Build a read-only historical retrieval service over blocks active at cutoff."""
        canonical = self.core.canonical

        class _AsOfCanonicalStore:
            def get(self, memory_id: str):
                if memory_id not in allowed_ids:
                    return None
                memory = canonical.get(memory_id)
                if memory is None:
                    return None
                if memory.lifecycle is MemoryLifecycle.ACTIVE:
                    return memory
                return replace(memory, lifecycle=MemoryLifecycle.ACTIVE)

        historical_memories = tuple(
            replace(m, lifecycle=MemoryLifecycle.ACTIVE)
            if m.lifecycle is not MemoryLifecycle.ACTIVE
            else m
            for m in canonical.load_all()
            if m.memory_id in allowed_ids
        )
        lexical = BM25RetrievalProvider(historical_memories)
        provider = lexical
        if self.index is not None and self.embedding is not None and allowed_ids:
            all_vectors = self.index.vectors_for_scope(scope)
            scoped_vectors = {
                mid: vec for mid, vec in all_vectors.items() if mid in allowed_ids
            }
            if scoped_vectors:
                embed_fn = self._embed_cached

                class _AsOfDenseProvider:
                    def search(
                        self, query: MemoryRetrievalQuery
                    ) -> tuple[RetrievedMemoryCandidate, ...]:
                        q_vec = embed_fn(query.text)
                        q_norm = math.sqrt(sum(x * x for x in q_vec))
                        if q_norm <= 0.0:
                            return ()
                        scored: list[tuple[float, str]] = []
                        for mid, vec in scoped_vectors.items():
                            v_norm = math.sqrt(sum(x * x for x in vec))
                            if v_norm <= 0.0:
                                continue
                            cos = sum(
                                a * b for a, b in zip(q_vec, vec, strict=False)
                            ) / (q_norm * v_norm)
                            scored.append((cos, mid))
                        scored.sort(key=lambda pair: (-pair[0], pair[1]))
                        return tuple(
                            RetrievedMemoryCandidate(
                                memory_id=mid, provider="dense_as_of", score=score
                            )
                            for score, mid in scored[: query.limit]
                        )

                provider = HybridRRFProvider(
                    (
                        RetrievalArm("bm25", lexical),
                        RetrievalArm("dense", _AsOfDenseProvider()),
                    )
                )
        return MemoryRetrievalService(store=_AsOfCanonicalStore(), provider=provider)

    def _sealed_targets(
        self,
        scope: Scope,
        user_id: str,
        query: str,
        *,
        cutoff: datetime | None = None,
        cctx: dict | None = None,
        hard_isolation: bool = False,
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Compute forgotten/sealed (blocks, records) at the optional historical cutoff."""
        from mr_mem_aml import line_read

        if cutoff is not None and cctx is None:
            cctx = self._cutoff_context(scope, user_id, cutoff)
        all_records = (
            list(cctx["visible_records"])
            if cctx is not None
            else list(self.source.record_meta(user_id))
        )
        if not all_records and not any(
            m.scope == scope for m in self.core.canonical.load_all()
        ):
            return frozenset(), frozenset()
        fns = self._read_fns(scope, user_id, query, cutoff=cutoff, cctx=cctx)
        if not (fns["standing"] or fns["explicit_forgotten"] or fns["all_blocks"]):
            return frozenset(), frozenset()
        sb_s, rec_s = line_read.forgotten_targets(
            fns["standing"],
            fns["all_blocks"],
            all_records,
            step=fns["step"],
            sources=fns["sources"],
            pointers=fns["pointers"],
            message=fns["message"],
            blocks_of=fns["blocks_of"],
            similarity=fns["similarity"] if self.embedding is not None else None,
            explicit_forgotten=fns["explicit_forgotten"],
            hard_isolation=hard_isolation,
            embed_text=fns["embed_text"],
            matter_text=fns["matter_text"],
            all_records=all_records,
            parents=fns["parents"],
            threads=fns["threads"],
        )
        return frozenset(sb_s), frozenset(rec_s)

    # -- Add ------------------------------------------------------------

    def add(self, payload: object) -> dict:
        """Synchronous Add: prepare, compile, finish in the calling thread."""
        job = self.prepare_add(payload)
        if isinstance(job, dict):
            return job
        return self._run_windows(job)

    def _run_windows(self, job: AddJob) -> dict:
        """Compile every window that is due. Raw text is already stored and
        searchable, so a failed window does not fail Add: it is retried by the
        next Add or by flush, and counted."""
        request, blocks = job.request, 0
        while job is not None:
            try:
                blocks += self.finish_add(job, self.compile_job(job))["blocks"]
            except CompileTransient:
                raise  # 503: the client retries; never a 200 over a half-compiled window
            except CompileFailed as exc:
                self.window_failures += 1
                log.warning(
                    "window %s not compiled yet: %s",
                    job.window[0],
                    sanitize_log_text(exc, limit=300),
                )
                break
            job = self._window_job(request["user_id"], final=False, request=request)
        return {**_echo(request), "blocks": blocks}

    def _window_end(self, pending, final: bool) -> int | None:
        """How many pending messages the next window takes, or None to wait."""
        soft, hard = self.config.compile_window["soft"], self.config.compile_window["hard"]
        chars = self.config.compile_window.get("measure") == "chars"
        gap = self.config.compile_window.get("gap_minutes", 120) * 60
        work = self.config.scene == "work"

        def turn(prev, nxt) -> bool:
            if work:  # after the person's feedback, before the assistant's next report
                return prev.role == "user" and nxt.role != "user"
            return nxt.role == "user" and prev.role != "user"  # the person speaks again

        def breaks(prev, nxt) -> bool:
            return (
                nxt.session_id != prev.session_id
                or (
                    prev.time_given
                    and nxt.time_given
                    and (nxt.occurred_at - prev.occurred_at).total_seconds() >= gap
                )
                or turn(prev, nxt)
            )

        # size[i]: what the first i pending messages count toward the caps (messages or
        # characters); background notices are not compiled, so they do not count
        # compile_window.count_read (off): with compile_input.assistant_head, an assistant message
        # counts as much as step 1 reads of it, so a window holds about three times the history
        # and the instructions every window repeats are paid a third as often. Measured on BEAM
        # 100k (2026-11-01): 34 -> 11 windows, input -33%, output -28%, but stretches cut coarser
        # (81 -> 52) and 50.9 -> 46.5 in both passes; off
        head = (
            int((self.config.compile_input or {}).get("assistant_head") or 0)
            if self.config.compile_window.get("count_read")
            else 0
        )
        size = [0]
        for _, m in pending:
            counted = not is_noise(m.role, m.content)
            length = len(m.content)
            if head and m.role == "assistant" and not m.speaker:
                length = min(length, head)
            size.append(size[-1] + (length if chars else 1) * int(counted))
        n = len(pending)
        # at most this many messages per window as well: step 1 writes, per SB, the messages it
        # covers, so its output grows with the count; a window of 500 short messages (40k chars,
        # under soft) ran its output past 16000 tokens three times and kept only its raw text
        cap = int(self.config.compile_window.get("max_messages") or 0)
        for i in range(1, n):
            if size[i] > hard or (cap and i > cap):
                break
            if size[i] >= soft and breaks(pending[i - 1][1], pending[i][1]):
                return i
        if cap and n > cap:  # past the cap: the last natural breakpoint in its second half
            fit = [i for i in range(1, cap + 1) if size[i] <= hard]
            nat = [i for i in fit if i >= cap // 2 and breaks(pending[i - 1][1], pending[i][1])]
            return nat[-1] if nat else max([1, *fit])
        if size[n] >= hard:  # the most that fits under hard, at least one message
            return max(1, max(i for i in range(n + 1) if size[i] <= hard))
        return n if final and n else None

    def _episode_break(self, prev, nxt) -> bool:
        """A session change, or a long pause (compile_window.gap_minutes) at a turn boundary:
        an episode ends. A reply that comes after the pause still answers the message before
        it, so a pause inside a turn ends nothing."""
        if nxt.session_id != prev.session_id:
            return True
        gap = self.config.compile_window.get("gap_minutes", 120) * 60
        if not (
            prev.time_given
            and nxt.time_given
            and (nxt.occurred_at - prev.occurred_at).total_seconds() >= gap
        ):
            return False
        if self.config.scene == "work":  # after the person's feedback, before the next report
            return prev.role == "user" and nxt.role != "user"
        return nxt.role == "user" and prev.role != "user"  # the person speaks again

    def plan_episodes(self, user_id: str, final: bool) -> list[tuple[int, int]]:
        """Owner thread: the backlog cut into episodes ([first_seq, last_seq], at session
        changes and long pauses), each compiled on its own - whole step 1 and step 2, its windows
        in order - beside the others. Not ``final``: the last episode may still go on and is
        left to the ordinary windows. Nothing while a journaled window waits to be applied."""
        if self.source.open_window(user_id) is not None:
            return []
        pending = self.source.pending(user_id)
        if not pending:
            return []
        episodes, start = [], 0
        for i in range(1, len(pending)):
            if self._episode_break(pending[i - 1][1], pending[i][1]):
                episodes.append((pending[start][0], pending[i - 1][0]))
                start = i
        if final:
            episodes.append((pending[start][0], pending[-1][0]))
        return episodes

    def _window_job(
        self,
        user_id: str,
        *,
        final: bool,
        archive: bool | None = None,
        request: dict | None = None,
        within: tuple[int, int] | None = None,
        parallel: bool = False,
    ) -> AddJob | None:
        """Owner thread: the next due compile window of a user, if any. ``within``: only the
        messages of one episode (plan_episodes), compiled beside other episodes."""
        archive = final if archive is None else archive
        request = request or {"request_id": None, "user_id": user_id, "session_id": None}
        # another episode's window may be journaled and not yet applied: never take it over
        journaled = None if within is not None else self.source.open_window(user_id)
        if journaled is not None:  # crash between journal and apply: apply it
            wid, first, last, compiled = journaled
            messages = self.source.messages_between(user_id, first, last)
            seqs = self.source.seqs_between(user_id, first, last)
            if len(seqs) < compiled.get("kept", len(seqs)):  # its messages not all here yet
                return None
            # Old journals did not record the boundary. Replay them as incremental;
            # an explicit archive can still finalize their open stretches afterwards.
            tail = compiled.get("tail", True)
            archive_flag = compiled.get("archive", not tail)
            window = (wid, seqs, tail)
            return AddJob(request, messages, (), {}, compiled, window, archive=archive_flag)
        pending = self.source.pending(user_id, within)
        # a forked session repeats its parent's messages (same role, words and time): those
        # were compiled where they were first stored, so a run of them is a window of raw
        # text only; what the fork goes on to say is compiled with them as CONTEXT and links
        # to the parent's steps (user 11-13: the fork joins the one trunk)
        repeated = self.source.repeated(user_id, (seq for seq, _ in pending))
        if pending and pending[0][0] in repeated:
            run = next((i for i, (s, _) in enumerate(pending) if s not in repeated), len(pending))
            seqs = tuple(seq for seq, _ in pending[:run])
            self._copy_windows.add(f"{user_id}:w{seqs[0]}")
            return AddJob(
                request,
                tuple(m for _, m in pending[:run]),
                (),
                {},
                None,
                (f"{user_id}:w{seqs[0]}", seqs, False),
                parallel=parallel,
            )
        cut = next((i for i, (s, _) in enumerate(pending) if s in repeated), None)
        if cut is not None:  # copies come next: what is before them is a window of its own
            pending = pending[:cut]
            final = True
        end = self._window_end(pending, final)
        if end is None:
            return None
        seqs = tuple(seq for seq, _ in pending[:end])
        messages = tuple(m for _, m in pending[:end])
        # the next message waiting already starts another session or comes after a long pause:
        # this window ends its episode - no tail held back for a session that is over, and its
        # stretches close here instead of hanging open into the next session
        episode_end = end < len(pending) and self._episode_break(
            pending[end - 1][1], pending[end][1]
        )
        carry = not ((final and end == len(pending)) or episode_end)
        closes_archive = (bool(archive) and end == len(pending)) or episode_end
        cap = int(self.config.compile_window.get("max_chars_per_user") or 0)
        if cap and (user_id in self._capped or self.source.chars_before(user_id, seqs[0]) >= cap):
            # a user's history past the cap keeps its raw text only (searchable as P1 is):
            # compile cost is every token read, and a few histories hold most of the tokens
            if user_id not in self._capped:
                log.warning(
                    "user %s passed compile_window.max_chars_per_user=%d: the rest of the "
                    "history keeps its raw text only (no SBs)", user_id, cap,
                )
            self._capped.add(user_id)
            self._capped_windows.add(f"{user_id}:w{seqs[0]}")
        known = {"language": self.language_of(user_id)}
        if f"{user_id}:w{seqs[0]}" not in self._capped_windows:
            known["link_pool"] = self._link_pool(user_id, user_scope(user_id), messages)
        return AddJob(
            request,
            messages,
            self._context(messages[0]),
            known,
            None,
            (f"{user_id}:w{seqs[0]}", seqs, carry),
            archive=closes_archive,
            parallel=parallel,
        )

    def language_of(self, user_id: str) -> str:
        """The person's language, decided once per user from the
        person's own messages stored so far, then kept (the prompt follows it)."""
        if user_id not in self._language:
            from mr_mem_aml.moves import person_language

            mine = [
                m.content
                for m in self.source.messages_between(user_id, 0, 2**62)
                if m.role == "user" and not is_noise(m.role, m.content)
            ]
            self._language[user_id] = person_language(mine)
        return self._language[user_id]

    def _context(self, first) -> tuple:
        """Earlier messages of the session shown as CONTEXT."""
        return self.source.context_before(first, self.config.context_messages)

    def prepare_add(self, payload: object) -> AddJob | dict:
        """Owner thread: persist raw text once; return a response or a compile job."""
        request = validate_add(payload, privacy=self.config.privacy)
        ingest_mode, _, _, _ = _privacy_flags(self.config.privacy)
        raw_msgs = (
            None
            if ingest_mode != "off"
            else (payload.get("messages") if isinstance(payload, dict) else None)
        )
        rid = request["request_id"]
        try:
            status = self.source.put_request(
                request, received_at=self._clock.now(), raw_messages=raw_msgs
            )
        except RequestConflict as exc:
            raise ConflictingReplay(str(exc)) from exc
        if status == "done":
            return {**_echo(request), "replayed": True}
        messages = self.source.request_messages(rid)
        if self.raw is not None:  # raw evidence is searchable before any compile
            from mr_mem_aml.raw_arm import units_for

            self.raw.add(units_for(rid, messages, self.config.raw_split))
        self.source.set_done(rid)  # stored and searchable; windows compile later
        job = self._window_job(request["user_id"], final=False, request=request)
        return job if job is not None else {**_echo(request), "blocks": 0}

    def compile_job(self, job: AddJob) -> str:
        """Any thread: the model call. Touches no store."""
        if job.compiled is not None:
            return job.compiled
        if job.window is not None and job.window[0] in self._copy_windows:
            self.compile_copies += 1  # a fork's repeat of messages compiled elsewhere: raw only
            return self._journal(job, (), len(job.messages), copy=True)
        if job.window is not None and job.window[0] in self._capped_windows:
            self.compile_capped += 1  # past the user's cap: raw only, no model call
            return self._journal(job, (), len(job.messages), raw_only=True)
        known_lines = dict(job.known_lines or {})
        if "link_pool" in known_lines:  # the candidates are picked here, off the owner thread
            try:
                known_lines.update(self._link_steps(known_lines.pop("link_pool")))
            except Exception as exc:  # noqa: BLE001 - no candidates: step 1 links within the window
                log.warning("link candidates not built: %s", sanitize_log_text(exc, limit=200))
        trace: dict = {}  # step 1's output and audit, kept in the journal
        try:
            started = time.monotonic()
            # even the last window may stop where its SBs close; the flush goes on
            blocks, kept = self.compiler.compile(
                job.messages,
                job.context,
                known_lines,
                window=True,
                trace=trace,
                tail=job.window[2],
            )
            log.info(
                "compiled %s: %d messages -> %d blocks in %.1fs",
                job.request["request_id"] or job.window[0],
                len(job.messages),
                len(blocks),
                time.monotonic() - started,
            )
            if trace and "moves" in trace:
                log.info(
                    "moves %s: %d SBs, %d of them the person's",
                    job.request["request_id"] or job.window[0],
                    len(blocks),
                    sum(bool(m["move"]) for m in trace["moves"]),
                )
        except CompileError as exc:
            if isinstance(exc, CompileTransportError):
                raise CompileTransient(str(exc)) from exc
            if self.config.defer_failed_windows and _deferrable(exc) and job.window is not None:
                # never left at the head of the queue: the window is journaled as deferred,
                # the cursor moves on, and `backfill` retries it later (raw stays searchable)
                safe_err = sanitize_log_text(exc, limit=300)
                log.warning("window deferred: %s: %s", job.window[0], safe_err)
                data = self._journal(job, (), len(job.messages), raw_only=True)
                data["deferred_reason"] = safe_err
                return data
            if self.config.keep_raw_on_compile_failure:
                log.warning(
                    "compile failed, kept raw only: %s: %s",
                    job.request["request_id"] or (job.window or ("",))[0],
                    sanitize_log_text(exc, limit=300),
                )
                self.compile_failed_kept_raw += 1
                return self._journal(job, (), len(job.messages), raw_only=True)
            if self.config.skip_rejected_compiles and "rejected the request" in str(exc):
                # The provider permanently refuses this input (e.g. content
                # moderation). Raw evidence stays stored and searchable; this
                # request just yields no compiled Blocks. Counted, never silent.
                log.warning(
                    "compile rejected, kept raw only: %s: %s",
                    job.request["request_id"] or job.window[0],
                    sanitize_log_text(exc, limit=300),
                )
                self.compile_rejected += 1
                return self._journal(job, (), len(job.messages), raw_only=True)
            raise CompileFailed(str(exc)) from exc
        if known_lines.get("known"):  # N id -> node id, journaled so the links can be replayed
            trace["known"] = known_lines["known"]
            if "open_refs" in known_lines:
                trace["open_refs"] = known_lines["open_refs"]
        return self._journal(job, blocks, kept, trace)

    def _journal(
        self,
        job: AddJob,
        blocks,
        kept: int | None = None,
        trace: dict | None = None,
        *,
        raw_only: bool = False,
        copy: bool = False,
    ) -> dict:
        data = blocks_to_json(blocks, self.compiler.version)
        data["kept"] = len(job.messages) if kept is None else kept
        data["tail"] = job.window[2] or data["kept"] < len(job.messages)
        data["archive"] = bool(job.archive) and data["kept"] == len(job.messages)
        if raw_only:
            data["raw_only"] = True
        if copy:
            data["copy"] = True
        if trace:  # kept for audit and replay, never ingested
            data["assembly"] = trace
        return data

    def finish_add(self, job: AddJob, compiled: str) -> dict:
        """Owner thread: journal, admit, project, derive Path A; the model calls of placement made
        here, in turn. RuntimeHost drives finish_steps instead, with those calls off the owner
        thread."""
        return self._drive_steps(self.finish_steps(job, compiled))

    @staticmethod
    def _drive_steps(steps):
        sent, thrown = None, None
        while True:
            try:
                call = steps.throw(thrown) if thrown is not None else steps.send(sent)
            except StopIteration as done:
                return done.value
            try:
                sent = (
                    [c[0](*c[1:]) for c in call] if isinstance(call, list) else call[0](*call[1:])
                )
                thrown = None
            except Exception as exc:  # noqa: BLE001 - handed back to the step that asked
                sent, thrown = None, exc

    def finish_steps(self, job: AddJob, compiled: str):
        """finish_add as a generator: yields each model call of placement as (fn, *args), or a
        list of such calls that need nothing of each other (their results come back as a list),
        and gets the result back, so only the store work needs the owner thread (2026-10-31:
        step 2, threads and summaries ran on it, one user at a time, whatever
        compile_concurrency said)."""
        return (yield from self._finish_window(job, compiled))

    def _finish_window(self, job: AddJob, compiled: dict) -> dict:
        wid, seqs, tail_flag = job.window
        user_id = job.request["user_id"]
        kept = compiled.get("kept", len(job.messages))
        self.source.put_window(wid, user_id, seqs[0], seqs[kept - 1], compiled)
        # the first journal entry wins: a second compile of the same window applies that one, never
        # its own output, and a window already applied is not applied again
        status, compiled = self.source.window(wid)
        kept = compiled.get("kept", len(job.messages))
        if status == "done":
            return {"window": wid, "messages": kept, "blocks": 0, "replayed": True}
        scope = user_scope(user_id)
        blocks = blocks_from_json(compiled)
        self._pending_known_nodes = (compiled.get("assembly") or {}).get("known")
        try:
            committed = self._admit(scope, wid, blocks)
        finally:
            self._pending_known_nodes = None
        if self.embedding is not None and committed:
            # the SB index embeds each SB's matter (or content fallback) plus optional logic:
            # fetched here in batches off the owner thread into the embedding cache, keeping
            # optional logic isolated so a logic embedding fault never drops primary prefetch
            matter_prefetch = []
            logic_prefetch = []
            for m in committed:
                attrs = dict(m.attributes)
                mt = str(attrs.get("matter") or "").strip()
                matter_prefetch.append(mt if mt else m.content)
                lg = str(attrs.get("logic") or "").strip()
                if lg:
                    logic_prefetch.append(lg)
            try:
                yield (self._embed_texts, list(dict.fromkeys(matter_prefetch)))
            except Exception as exc:  # noqa: BLE001 - the projection embeds them itself, slower
                log.warning(
                    "SB matter vectors for %s not prefetched: %s",
                    wid,
                    sanitize_log_text(exc, limit=200),
                )
            if logic_prefetch:
                try:
                    yield (self._embed_texts, list(dict.fromkeys(logic_prefetch)))
                except Exception as exc:  # noqa: BLE001 - optional subspace never blocks commit
                    log.warning(
                        "SB logic vectors for %s not prefetched: %s",
                        wid,
                        sanitize_log_text(exc, limit=200),
                    )
        self._project([m.memory_id for m in committed], scope=scope)
        self._bump_generation(user_id)
        at = max(m.occurred_at for m in job.messages[:kept])
        placement = compiled.get("placement")
        last_seq = seqs[min(kept, len(seqs)) - 1]
        if placement is None and not committed:
            # no SB (capped, or a compile that kept raw only): nothing to place. Going on,
            # the stretch step averaged no vectors once a user had 8 closed stretches and
            # failed the window every time it was retried
            placement = {}
            if compiled.get("deferred_reason"):
                # step 1 deferred: the stretch left open before it must not wait across the gap
                placement["sealed"] = self._seal_open_stretch(
                    user_id, wid, last_seq, set(),
                    session=job.messages[0].session_id if job.parallel else None,
                )
            self.source.add_to_window(wid, "placement", placement)
        if placement is None:  # the stretch layer; a journaled one is applied without a model call
            is_archive = compiled.get(
                "archive", not compiled.get("tail", tail_flag or kept < len(job.messages))
            )
            try:
                placement = yield from self._stretch(
                    user_id, scope, compiled, committed, at, tail=not is_archive,
                    before_seq=seqs[0] if job.backfill else None,
                    session=job.messages[0].session_id if job.parallel else None,
                )
            except CompileTransient:
                raise  # the window stays 'compiled': the retry applies it (open_window)
            except CompileFailed as exc:
                defer = self.config.defer_failed_windows and _deferrable(exc.__cause__ or exc)
                if not (defer or self.config.keep_raw_on_compile_failure):
                    raise
                log.warning(
                    "placement failed, SBs kept without stretches: %s: %s",
                    wid,
                    sanitize_log_text(exc, limit=300),
                )
                if not defer:
                    self.compile_failed_kept_raw += 1
                # step 1's links do not depend on step 2: kept (12-03: 2 windows of beam100k
                # lost all their links, 3 of them across sessions, when step 2 failed)
                placement = {
                    "links": "step1",
                    "known": (compiled.get("assembly") or {}).get("known", {}),
                    "degraded_stretch": True,
                    # the stretch left open before this window is sealed, so the bad o1..on
                    # never flow into the next window's step 2
                    "sealed": [] if job.backfill else self._seal_open_stretch(
                        user_id, wid, last_seq, {m.memory_id for m in committed},
                        session=job.messages[0].session_id if job.parallel else None,
                    ),
                }
                if defer:
                    placement["deferred_reason"] = sanitize_log_text(exc, limit=300)
            self.source.add_to_window(wid, "placement", placement)
        self._grow_moves(
            scope,
            blocks,
            committed,
            placement,
            at,
            open_refs=(compiled.get("assembly") or {}).get("open_refs"),
            first_at=min(m.occurred_at for m in job.messages[:kept]),
        )
        if placement.get("threads") or placement.get("standalone") or placement.get("summaries"):
            self.source.put_threads(
                user_id,
                wid,
                seqs[min(kept, len(seqs)) - 1],
                {
                    **placement.get("taken_in", {}),
                    **{
                        m.memory_id: t
                        for m, t in zip(committed, placement.get("threads") or (), strict=True)
                        if t
                    },
                },
                placement.get("summaries", {}),
                placement.get("origins", {}),
                standalone=placement.get("standalone", {}),
            )
            self._bump_generation(user_id)
        if self.embedding is not None:
            # the texts a Search ranks by (each SB's matter/first line, each stretch summary),
            # embedded here in one batch off the owner thread: left to the Search, they were
            # embedded one by one on the owner thread, and Searches queued past a 20-second gateway
            texts = [self._matter_text(m) for m in committed]
            texts += [m.content.split("\n")[0] for m in committed]
            texts += [s for s in (placement.get("summaries") or {}).values() if s]
            missing = [t for t in dict.fromkeys(texts) if t and t not in self._vectors]
            if missing:
                try:
                    got = yield (self._embed_texts, missing)
                    self._vectors.update(zip(missing, got, strict=True))
                except Exception as exc:  # noqa: BLE001 - a Search embeds them itself, slower
                    log.warning(
                        "vectors for %s not prefetched: %s",
                        wid,
                        sanitize_log_text(exc, limit=200),
                    )
        reason = compiled.get("deferred_reason") or placement.get("deferred_reason")
        if reason:
            self.source.set_window_deferred(wid, reason)
            self.windows_deferred += 1
        else:
            self.source.set_window_done(wid)
        return {"window": wid, "messages": kept, "blocks": len(committed)}

    def _seal_open_stretch(
        self, user_id: str, wid: str, last_seq: int, exclude: set[str],
        *, session: str | None = None,
    ) -> list[dict]:
        """Close every stretch left open (no summary) whose members are not this window's: one
        member stands alone again; more get a placeholder summary that `backfill` overwrites.
        A window that failed must not hand its open o1..on on to the next one. ``session``
        (episodes compiled side by side): only that session's stretches - the others belong to
        episodes still under way."""
        sealed: list[dict] = []
        for t, x in self.source.threads(user_id).items():
            if x["summary"] or set(x["members"]) & exclude:
                continue
            mems = [m for b in x["members"] if (m := self.core.canonical.get(b)) is not None]
            if session is not None and not (
                mems and mems[-1].provenance.source_refs[-1].session_id == session
            ):
                continue
            receipt = f"seal:{wid}"
            if len(mems) < 2:
                self.source.put_threads(
                    user_id, receipt, last_seq, {}, {},
                    standalone={b: t for b in x["members"]},
                )
                sealed.append({"thread": t, "members": x["members"], "kind": "standalone"})
            else:
                text = f"[degraded] {self._plain_sb(mems[0])} -> {self._plain_sb(mems[-1])}"
                self.source.put_threads(user_id, receipt, last_seq, {}, {t: text})
                sealed.append({"thread": t, "members": x["members"], "kind": "summary"})
        if sealed:
            self._bump_generation(user_id)
        return sealed

    def _thread_session(self, thread: dict) -> str | None:
        for b in reversed(thread["members"]):
            if (m := self.core.canonical.get(b)) is not None:
                return m.provenance.source_refs[-1].session_id
        return None

    def _first_seq(self, memory_id: str) -> int:
        memory = self.core.canonical.get(memory_id)
        if memory is None:
            return 0
        return min(
            self.source.seqs_of(r.record_id for r in memory.provenance.source_refs) or [0]
        )

    def _admit(
        self,
        scope,
        rid,
        blocks,
        *,
        known_nodes: dict[str, str] | None = None,
    ) -> list:
        if known_nodes is None:
            known_nodes = getattr(self, "_pending_known_nodes", None)
        admission = self.core.semantic_admission(
            sources=self.source, clock=self._clock, origin_runtime_id=ORIGIN
        )
        tree = self.tree_for(scope) if any(b.contradicts for b in blocks) else None
        committed = []
        for index, block in enumerate(blocks):
            refs = []
            for record_id in block.source_record_ids:
                message = self.source.message_by_record(record_id)
                if message is None:
                    raise RetryableError(f"raw record vanished: {record_id}")
                refs.append(message.ref)
            refs.sort(key=lambda ref: (ref.occurred_at, ref.record_id))
            contradicts_ids: list[str] = []
            if block.contradicts and allows_settlement(block.holder, block.stance):
                own_map = None
                if block.pointers:
                    try:
                        own_map = (json.loads(block.pointers) or {}).get("own")
                    except (ValueError, TypeError):
                        own_map = None
                has_human_own = any(
                    (own_map is None or (r.record_id in own_map and own_map[r.record_id] != []))
                    and (m := self.source.message_by_record(r.record_id)) is not None
                    and m.role == "user"
                    for r in refs
                )
                if has_human_own:
                    blk_times = [
                        r.occurred_at for r in refs if self.source.time_given(r.record_id)
                    ]
                    blk_ev = max(blk_times) if blk_times else None
                    blk_seqs = self.source.seqs_of(r.record_id for r in refs)
                    for ref_key in block.contradicts:
                        target_mem = None
                        if (
                            ref_key.startswith("b")
                            and ref_key[1:].isdecimal()
                            and 0 < int(ref_key[1:]) <= index
                        ):
                            target_mem = committed[int(ref_key[1:]) - 1]
                        elif known_nodes and ref_key in known_nodes and tree is not None:
                            try:
                                node_blk = tree.lines.get_node(known_nodes[ref_key]).block_id
                            except KeyError:
                                node_blk = None
                            if node_blk:
                                target_mem = self.core.canonical.get(node_blk)
                        if (
                            target_mem is None
                            or target_mem.scope != scope
                            or target_mem.memory_id in contradicts_ids
                        ):
                            continue
                        if blk_ev is not None and self._timed(target_mem):
                            t_at = self._said_source_time(target_mem)
                            if t_at is not None and blk_ev < t_at:
                                continue
                        elif blk_seqs:
                            t_seqs = self.source.seqs_of(
                                r.record_id for r in target_mem.provenance.source_refs
                            )
                            if t_seqs and min(blk_seqs) < min(t_seqs):
                                continue
                        contradicts_ids.append(target_mem.memory_id)
                        if len(contradicts_ids) >= 64:
                            break
            committed.append(
                admission.admit(
                    SemanticMemoryCandidate(
                        semantic_id=f"aml:{rid}:{index}",
                        scope=scope,
                        content=block.content,
                        source_refs=tuple(refs),
                        compiler_version=PROMPT_VERSION,
                        attributes=((("standing", "true"),) if block.standing else ())
                        + (
                            (("spans", json.dumps({r: list(p) for r, p in block.spans})),)
                            if block.spans
                            else ()
                        )
                        + ((("pointers", block.pointers),) if block.pointers else ())
                        + ((("matter", block.matter),) if block.matter else ())
                        + ((("logic", block.logic),) if block.logic else ())
                        + ((("holder", block.holder),) if block.holder else ())
                        + ((("stance", block.stance),) if block.stance else ()),
                        contradicts_memory_ids=tuple(contradicts_ids),
                    )
                )
            )
            self._link_blocks(committed[-1])
            self._index_pieces(
                [ref.record_id for ref in committed[-1].provenance.source_refs]
            )
        return committed

    def _project(self, memory_ids: list[str] | None = None, *, scope=None) -> None:
        if self.index is None:
            return
        from mr_mem.memory.projection import ProjectionWorker

        worker = ProjectionWorker(
            self.core.canonical.projection_queue(), self.index.writer(), target=self.index.target
        )
        if memory_ids is not None:
            remaining = list(dict.fromkeys(memory_ids))
            if remaining:
                while True:
                    succeeded, failed = worker.run_once(limit=64, memory_ids=remaining)
                    if failed:
                        raise RetryableError(
                            "dense projection failed; request not yet searchable"
                        )
                    if not succeeded:
                        break
            if scope is not None:
                same_scope = [
                    m.memory_id
                    for m in self.core.canonical.load_all()
                    if m.scope == scope
                ]
                if same_scope:
                    worker.run_once(limit=64, memory_ids=same_scope)
                self.index.retry_pending_logic(scope)
            return
        while True:
            succeeded, failed = worker.run_once(limit=64)
            if failed:
                raise RetryableError("dense projection failed; request not yet searchable")
            if not succeeded:
                break
        self.index.retry_pending_logic(scope)

    def _span_of(self, memory, user_id: str) -> str:
        """The time range of an SB's messages (message time, from the raw's own stamps; with no
        time given, the session's date), "" when there is none."""
        refs = memory.provenance.source_refs
        tz = timedelta(minutes=self.config.tz_minutes)  # the person's clock
        given = sorted(r.occurred_at + tz for r in refs if self.source.time_given(r.record_id))
        if given:
            a, b = given[0].strftime("%Y-%m-%d %H:%M"), given[-1].strftime("%Y-%m-%d %H:%M")
            return a if a == b else f"{a} - {b}"
        session_at = self.source.session_times(user_id)
        got = [session_at[r.record_id] for r in refs if r.record_id in session_at]
        return f"session began {(min(got) + tz).strftime('%Y-%m-%d')}" if got else ""

    # -- compile input: the earlier steps step 1 may link to (design 4.6, user 11-11) --------

    def _same_step(self, a: dict, b: dict) -> bool:
        """Two SBs compiled from mostly the same messages are one step (forked sessions repeat
        the same history: work2's 6094 records are 4899 distinct), not a succession: they are
        neither candidates for each other nor linked to each other (devlog tree_link2.same_step).
        Keys are (role, content, time) of the source messages, as the fork copies share them."""
        n = len(a["keys"] & b["keys"])
        return n > 0 and n >= 0.5 * min(len(a["keys"]), len(b["keys"]))

    def _step_keys(self, memory) -> frozenset:
        keys = self._keys_cache.get(memory.memory_id)
        if keys is None:
            keys = frozenset(
                (
                    m.role,
                    m.speaker,
                    m.content,
                    m.occurred_at.isoformat() if m.time_given else None,
                )
                for r in memory.provenance.source_refs
                if (m := self.source.message_by_record(r.record_id)) is not None
            )
            if len(self._keys_cache) > 50_000:
                self._keys_cache.clear()
            self._keys_cache[memory.memory_id] = keys
        return keys

    def _fork_keys(self, memory) -> frozenset:
        """The keys a step is compared by for fork copies: its own sources, or its whole
        compile window's messages when its sources are most of that window (a forked history
        is compiled window by window, so each copy's SBs together hold the shared messages)."""
        # a compiled step's window is journaled once and never changes: computed once per step
        # (every window of a backfill looks at all earlier steps)
        cached = self._fork_cache.get(memory.memory_id)
        if cached is not None:
            return cached
        own = self._step_keys(memory)
        seqs = self.source.seqs_of(r.record_id for r in memory.provenance.source_refs)
        if not seqs:
            return own
        window = self.source.window_containing(memory.scope.user_id or "", min(seqs), max(seqs))
        if not window:
            return own  # not journaled yet: not cached, asked again once it is
        keys = frozenset(
            (
                m.role,
                m.speaker,
                m.content,
                m.occurred_at.isoformat() if m.time_given else None,
            )
            for m in window
        )
        out = keys if len(own) >= 0.5 * len(keys) else own
        if len(self._fork_cache) > 50_000:
            self._fork_cache.clear()
        self._fork_cache[memory.memory_id] = out
        return out

    def _said_at(self, memory) -> datetime:
        """When a step's words were first said (the source's times only); fixed once compiled,
        cached, for every window of a backfill asks again."""
        at = self._at_cache.get(memory.memory_id)
        if at is None:
            times = [
                r.occurred_at
                for r in memory.provenance.source_refs
                if self.source.time_given(r.record_id)
            ]
            at = self._at_cache[memory.memory_id] = min(times) if times else memory.occurred_at
        return at

    def _said_after(self, a, b) -> bool:
        """Whether step ``a`` was said after step ``b``. Their source times are compared only
        when both have them; otherwise the order they were taken in (seq): a source with no
        time carries the time it was taken in, a different clock (12-03: beam100k's few dated
        messages are from 2024, the rest stamped at ingest, and links from an SB holding a
        dated message to any earlier undated SB were dropped as "said later")."""
        if self._timed(a) and self._timed(b):
            return self._said_at(a) > self._said_at(b)
        sa = self.source.seqs_of(r.record_id for r in a.provenance.source_refs)
        sb = self.source.seqs_of(r.record_id for r in b.provenance.source_refs)
        if not sa or not sb:
            return self._said_at(a) > self._said_at(b)
        return min(sa) > min(sb)

    def _timed(self, memory) -> bool:
        return any(self.source.time_given(r.record_id) for r in memory.provenance.source_refs)

    def _can_settle(self, setter, target) -> bool:
        """Reject self-settle and backward-in-time settlements when both have source clocks."""
        if setter.memory_id == target.memory_id:
            return False
        if self._timed(setter) and self._timed(target):
            by_ev = self._evidence_time(setter)
            target_at = self._said_source_time(target)
            if by_ev is not None and target_at is not None:
                return by_ev >= target_at
        return not self._said_after(target, setter)

    def _extract_own_quote(self, memory, max_chars: int) -> str:
        """Owner thread only: extract a compact read-only excerpt of the person's own words
        for a historical SB, strictly skipping assistant messages and pasted spans."""
        if max_chars <= 0:
            return ""
        from mr_mem_aml.line_read import cut_chars
        from mr_mem_aml.moves import _without, item_spans

        ptr = self._pointers.get(memory.memory_id) or {}
        own_map = ptr.get("own") if isinstance(ptr.get("own"), dict) else None
        is_chars = bool(ptr.get("chars"))
        pasted_map = ptr.get("pasted") if isinstance(ptr.get("pasted"), dict) else {}
        rids = (
            list(own_map.keys())
            if own_map
            else [r.record_id for r in memory.provenance.source_refs]
        )
        parts: list[str] = []
        acc_len = 0
        for rid in rids:
            msg = self.source.message_by_record(rid)
            if msg is None or msg.role != "user":
                continue
            text = msg.content or ""
            if not text.strip():
                continue
            if rid in pasted_map and pasted_map[rid] is None:
                continue
            raw_pasted: list = []
            if rid in pasted_map and isinstance(pasted_map[rid], list | tuple):
                raw_pasted.extend(pasted_map[rid])
            for sp in self._pasted(rid):
                raw_pasted.append(sp)
            char_pasted: list[list[int]] = []
            para_pasted: list = []
            for item in raw_pasted:
                if (
                    isinstance(item, list | tuple)
                    and len(item) == 2
                    and all(isinstance(v, int) for v in item)
                ):
                    char_pasted.append([int(item[0]), int(item[1])])
                elif isinstance(item, int) or (
                    isinstance(item, list | tuple) and len(item) == 3
                ):
                    para_pasted.append(item)
            if para_pasted:
                char_pasted.extend(item_spans(text, para_pasted))
            if is_chars and own_map is not None and rid in own_map:
                own_sp = own_map[rid]
                if own_sp == []:
                    continue
                base_spans = (
                    [[0, len(text)]]
                    if own_sp is None
                    else [
                        [int(x[0]), int(x[1])]
                        for x in own_sp
                        if isinstance(x, list | tuple) and len(x) == 2
                    ]
                )
            else:
                base_spans = [[0, len(text)]]
            if not base_spans:
                continue
            clean_spans = _without(base_spans, char_pasted, text) if char_pasted else base_spans
            if not clean_spans:
                continue
            piece = cut_chars(text, clean_spans)
            if piece:
                parts.append(piece)
                acc_len += len(piece) + 1
                if acc_len >= max_chars * 2:
                    break
        if not parts:
            return ""
        flat = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if not flat:
            return ""
        if len(flat) > max_chars:
            if max_chars <= 1:
                return flat[:max_chars]
            flat = flat[: max_chars - 1].rstrip() + "…"
        return flat

    def _link_pool(self, user_id: str, scope, messages) -> dict:
        """Owner thread: the earlier steps step 1 may link to (design 4.6, user 11-11), and
        this window's own words to wake older ones with. Only steps said before this window;
        the selection and numbering happen in _link_steps, off the owner thread."""
        from mr_mem_aml.line_read import STAMP

        ci = self.config.compile_input or {}
        raw_quote_chars = ci.get("step1_step_quote_chars", 0)
        quote_chars = max(0, int(raw_quote_chars)) if raw_quote_chars is not None else 0
        raw_quote_top_k = ci.get("step1_step_quote_top_k", 8)
        quote_top_k = max(0, int(raw_quote_top_k)) if raw_quote_top_k is not None else 0

        tree = self.tree_for(scope)
        far = datetime(9999, 1, 1, tzinfo=UTC)
        # a window can hold the end of one session and the start of a session forked from it,
        # which starts at the same time as the first: cut at the window's last message, and
        # drop a link to a step said after the SB itself when the tree is grown (_grow_moves)
        first = min(m.occurred_at for m in messages)  # still in progress as of this window
        last = max(m.occurred_at for m in messages)
        timed_window = all(m.time_given for m in messages)
        last_seq = max(self.source.seqs_of(m.record_id for m in messages) or [2**62])
        sessions = {m.session_id for m in messages}
        node_of: dict[str, str] = {}
        for _, node_id, state in tree.nodes(far):
            node_of.setdefault(state.state_id, node_id)
        # what these sessions already hold, a fork's repeat of its parent's start included: the
        # steps compiled from it are this session's own earlier steps (user 11-13, one trunk)
        start = min(self.source.seqs_of(m.record_id for m in messages) or [0])
        held = self.source.session_keys(user_id, sessions, start)
        pool: dict[str, dict] = {}
        for memory in self.core.canonical.load_all():
            if (
                memory.scope != scope
                or memory.lifecycle is not MemoryLifecycle.ACTIVE
                or memory.memory_id not in node_of
            ):
                continue
            at = self._said_at(memory)
            # only what was said before this window's end: by time when both sides have one,
            # else by the order taken in (a source with no time carries its ingest time)
            if timed_window and self._timed(memory):
                if at >= last:
                    continue
            elif min(self.source.seqs_of(r.record_id for r in memory.provenance.source_refs)
                     or [0]) >= last_seq:
                continue
            keys = self._fork_keys(memory)
            if not keys:
                continue
            text_plain = STAMP.sub("", memory.content.split("\n")[0]).strip()
            own_quote = self._extract_own_quote(memory, quote_chars) if quote_chars > 0 else ""
            pool[memory.memory_id] = {
                "id": memory.memory_id,
                "node": node_of[memory.memory_id],
                "text": text_plain,
                "matter": self._matter_text(memory),
                "own_quote": own_quote,
                "at": at,
                # the source gave no time: "at" is only the order (when it was taken in)
                "timed": any(
                    self.source.time_given(r.record_id) for r in memory.provenance.source_refs
                ),
                "keys": keys,
                "session": memory.provenance.source_refs[0].session_id,
                "mine": memory.provenance.source_refs[0].session_id in sessions
                or bool(self._step_keys(memory) & held),
                "open": tree.confirmed(node_of[memory.memory_id], first) is False,
            }
        return {
            "pool": pool,
            "sessions": sessions,
            # each of the person's messages wakes its own steps (design 4.6: by this batch's
            # content); one mean of the last few lost what a window said earlier on, e.g. a
            # report pasted from another agent in a window that ends on something else
            "queries": [
                m.content[:2000]
                for m in messages
                if m.role == "user" and not is_noise(m.role, m.content)
            ][-40:],
            "tz": self.config.tz_minutes,
            "lang": self.language_of(user_id),
            "quote_top_k": quote_top_k if quote_chars > 0 else 0,
        }

    def _link_steps(self, info: dict) -> dict:
        """Any thread: pick the candidates and number them (design 4.6 KNOWN_LINES): this
        session's most recent steps; the steps still in progress (the latest 6, plus 4 older
        ones nearest what this window is about); and steps woken by this window's words - from
        other sessions and other agents too when the history holds them (backfill). Fork copies
        of one step are shown once. A step whose messages this window repeats (the shared start
        of a forked session) stays a candidate: what the fork goes on to say builds on it, and
        the copy compiled here is kept from linking to it when the tree is grown (_grow_moves).
        The code assigns the N ids; the mapping to node ids is journaled with the window
        (assembly.known), so a compile can be replayed."""
        pool = info["pool"]
        if not pool:
            return {"steps": [], "known": {}}

        chosen: dict[str, dict] = {}
        woken_order: list[str] = []
        woken_seen: set[str] = set()

        recent = sorted(
            (e for e in pool.values() if e["mine"]), key=lambda e: e["at"]
        )
        immediate_recent_ids = {e["id"] for e in recent[-6:]}

        def take(entry: dict, *, woken: bool = False) -> None:
            eid = entry["id"]
            if woken and eid not in immediate_recent_ids and eid not in woken_seen:
                if eid in chosen:
                    woken_seen.add(eid)
                    woken_order.append(eid)
                    return
            if eid in chosen:
                return
            if any(self._same_step(entry, other) for other in chosen.values()):
                return  # one copy of a step compiled in forked sessions
            chosen[eid] = entry
            if woken and eid not in immediate_recent_ids and eid not in woken_seen:
                woken_seen.add(eid)
                woken_order.append(eid)

        for entry in recent[-12:]:  # this session's latest steps
            take(entry)
        day = sorted((e for e in pool.values() if e["open"]), key=lambda e: e["at"])
        for entry in day[-6:]:  # still in progress: the latest ones
            take(entry)
        # retrieval wakes older steps by what this window says (design 4.4: search the SBs
        # themselves, no summary); with no embedding, the person's words are matched lexically
        queries = info["queries"]
        older = [e for e in pool.values() if e["id"] not in chosen]

        def wake_text(entry: dict) -> str:
            return str(entry.get("matter") or entry["text"])

        def lex_text(entry: dict) -> str:
            mt = str(entry.get("matter") or "").strip()
            tx = entry["text"]
            return f"{mt} {tx}" if mt and mt != tx else tx

        if self.embedding is not None and queries and older:
            import numpy as np

            # the older in-progress steps are ranked too, and some of them may be chosen already
            texts = [
                *queries,
                *(wake_text(e) for e in older),
                *(wake_text(e) for e in day[:-6]),
            ]
            missing = [t for t in dict.fromkeys(texts) if t and t not in self._vectors]
            if missing:
                got = self._embed_texts(missing)
                self._vectors.update(zip(missing, got, strict=True))

            def unit(rows):
                m = np.array(rows, dtype=float)
                return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

            q = unit([self._vectors[t] for t in queries if t])

            def near(entries: list[dict]) -> list[dict]:
                """Each message's nearest, then each one's second, ...: a step near only one
                of the person's messages (a pasted report) is not crowded out by the rest."""
                if not entries:
                    return []
                sims = q @ unit([self._vectors[wake_text(e)] for e in entries]).T
                order = [np.argsort(-row)[:3] for row in sims]
                return list(
                    {
                        id(entries[j]): entries[j]
                        for rank in range(3)
                        for row in order
                        if rank < len(row)
                        for j in [row[rank]]
                    }.values()
                )

            older_open = day[:-6]
            older_closed = [e for e in older if not e["open"]]
            for entry in near(older_open)[:4]:  # in-progress intentions woken (design 4.6)
                take(entry, woken=True)
            if older_open:
                by_id = {e["id"]: e for e in older_open}
                lex_open = _rank_entity_lexical(
                    queries,
                    list(by_id),
                    {eid: lex_text(e) for eid, e in by_id.items()},
                )
                for eid in lex_open[:2]:
                    take(by_id[eid], woken=True)
            for entry in near(older):  # any earlier step woken, other sessions included
                if len(chosen) >= MAX_CANDIDATES - 4:
                    break
                take(entry, woken=True)
            # Reserve at least 4 rare-entity lexical slots exclusively for non-open historical
            # completed facts across all sessions (no day window), preventing older_open from
            # crowding out cross-session historical facts.
            rem_closed = [e for e in older_closed if e["id"] not in chosen]
            if rem_closed and len(chosen) < MAX_CANDIDATES:
                by_closed = {e["id"]: e for e in rem_closed}
                closed_added = 0
                for eid in _rank_entity_lexical(
                    queries,
                    list(by_closed),
                    {eid: lex_text(e) for eid, e in by_closed.items()},
                ):
                    if len(chosen) >= MAX_CANDIDATES or closed_added >= 4:
                        break
                    before_n = len(chosen)
                    take(by_closed[eid], woken=True)
                    if len(chosen) > before_n:
                        closed_added += 1
            rem_older = [e for e in older if e["id"] not in chosen]
            if rem_older and len(chosen) < MAX_CANDIDATES:
                by_id = {e["id"]: e for e in rem_older}
                for eid in _rank_entity_lexical(
                    queries,
                    list(by_id),
                    {eid: lex_text(e) for eid, e in by_id.items()},
                ):
                    if len(chosen) >= MAX_CANDIDATES:
                        break
                    take(by_id[eid], woken=True)
        elif queries and older:
            older_open = [e for e in day[:-6] if e["id"] not in chosen]
            older_closed = [e for e in older if not e["open"]]
            if older_open:
                by_open = {e["id"]: e for e in older_open}
                for eid in _rank_entity_lexical(
                    queries,
                    list(by_open),
                    {eid: lex_text(e) for eid, e in by_open.items()},
                )[:4]:
                    take(by_open[eid], woken=True)
            rem_closed = [e for e in older_closed if e["id"] not in chosen]
            closed_added = 0
            if rem_closed:
                by_closed = {e["id"]: e for e in rem_closed}
                for eid in _rank_entity_lexical(
                    queries,
                    list(by_closed),
                    {eid: lex_text(e) for eid, e in by_closed.items()},
                )[:12]:
                    if len(chosen) >= MAX_CANDIDATES:
                        break
                    before_n = len(chosen)
                    take(by_closed[eid], woken=True)
                    if len(chosen) > before_n:
                        closed_added += 1
            rem_older = [e for e in older if e["id"] not in chosen]
            if rem_older and closed_added < 12:
                by_id = {e["id"]: e for e in rem_older}
                for eid in _rank_entity_lexical(
                    queries,
                    list(by_id),
                    {eid: lex_text(e) for eid, e in by_id.items()},
                )[: max(0, 12 - closed_added)]:
                    if len(chosen) >= MAX_CANDIDATES:
                        break
                    take(by_id[eid], woken=True)
        steps = sorted(chosen.values(), key=lambda e: (e["at"], e["id"]))[:MAX_CANDIDATES]
        shown_ids = {e["id"] for e in steps}
        quote_top_k = int(info.get("quote_top_k", 0) or 0)
        quoted_ids: set[str] = set()
        if quote_top_k > 0:
            for eid in woken_order:
                if len(quoted_ids) >= quote_top_k:
                    break
                if eid in shown_ids and chosen[eid].get("own_quote"):
                    quoted_ids.add(eid)
        tz = timedelta(minutes=info["tz"])
        lang = info["lang"]
        here = {"zh": "本会话", "en": "this session"}[lang]
        elsewhere = {"zh": "其他会话", "en": "other session"}[lang]
        ongoing = {"zh": "进行中", "en": "in progress"}[lang]
        quote_label = "原话参考" if lang == "zh" else "own-words ref"
        lines, known = [], {}
        for n, entry in enumerate(steps, 1):
            ref = f"N{n}"
            known[ref] = entry["node"]
            where = here if entry["mine"] else elsewhere
            when_prefix = (
                (entry["at"] + tz).strftime("%Y-%m-%d %H:%M ") if entry["timed"] else ""
            )
            line = (
                # no time shown where the source gave none: the model would work out
                # "next week" from the day the message was taken in
                f"{ref} [{when_prefix}{where}"
                f"{' ' + ongoing if entry['open'] else ''}] {entry['text'][:200]}"
            )
            if entry["id"] in quoted_ids and entry.get("own_quote"):
                line = f'{line} | {quote_label}: "{entry["own_quote"]}"'
            lines.append(line)
        return {"steps": lines, "known": known,
                "open_refs": [f"N{i}" for i, entry in enumerate(steps, 1) if entry["open"]]}

    @staticmethod
    def _plain_sb(memory) -> str:
        from mr_mem_aml.line_read import STAMP

        return STAMP.sub("", memory.content.split("\n")[0]).strip()

    @staticmethod
    def _matter_text(memory) -> str:
        attrs = dict(getattr(memory, "attributes", None) or ())
        matter = str(attrs.get("matter") or "").strip()
        return matter if matter else MemoryRuntime._plain_sb(memory)

    @staticmethod
    def _wake_lex_text(memory) -> str:
        plain = MemoryRuntime._plain_sb(memory)
        matter = MemoryRuntime._matter_text(memory)
        return f"{matter} {plain}" if matter and matter != plain else plain

    def _stretch_item(self, memory, user_id: str) -> dict:
        return {"text": self._plain_sb(memory), "time": self._span_of(memory, user_id)}

    @staticmethod
    def _record_stretch_origin(
        earlier: list[tuple[str, str]],
        idx: int,
        thread_id: str,
        live: dict,
        node_of: dict[str, str],
        origins: dict[str, dict],
        taken_in: dict[str, str],
    ) -> None:
        kind, frm = earlier[idx]
        if kind == "b":  # an SB standing alone is taken up: it joins this stretch
            taken_in[frm] = thread_id
        else:
            last = [b for b in live[frm]["members"] if b in node_of][-1:]
            if last:
                origins[thread_id] = {"thread": frm, "step": last[0], "why": ""}

    def _earlier_candidates(
        self,
        scope,
        user_id: str,
        anchors: list,
        exclude_ids: set[str],
        *,
        node_of: dict[str, str] | None = None,
        known: dict | None = None,
        live: dict | None = None,
    ):
        tree = self.tree_for(scope)
        if node_of is None:
            far = datetime(9999, 1, 1, tzinfo=UTC)
            node_of = {}
            for _, node_id, state in tree.nodes(far):
                if state.state_id not in exclude_ids:
                    node_of.setdefault(state.state_id, node_id)
        if known is None:
            known = self.source.threads(user_id)
        if live is None:
            live = {t: x for t, x in known.items() if any(m in node_of for m in x["members"])}
        closed = [t for t, x in live.items() if x["summary"]]
        # what a stretch here may take up again (user 11-15): the closed stretches, and the SBs
        # standing alone (a course of one SB is no stretch and has no summary: the SB is its own
        # summary; it joins the stretch that takes it up). Offered per SB: each SB of the window
        # wakes the earlier SBs nearest it, and what they are in is offered; one pooled list for
        # the window left most of a window of unrelated things without their earlier course
        in_a_stretch = {m for x in known.values() for m in x["members"]}
        unit_of: dict[str, tuple[str, str]] = {
            m: ("t", t) for t in closed for m in live[t]["members"] if m in node_of
        }
        for b in node_of:
            if b not in in_a_stretch:
                unit_of[b] = ("b", b)
        old_text = {
            b: self._plain_sb(m)
            for b in unit_of
            if (m := self.core.canonical.get(b)) is not None
        }
        latest = [("t", t) for t in sorted(closed, key=lambda t: -live[t]["last_seq"])]
        earlier: list[tuple[str, str]] = latest[:8]
        if self.embedding is not None and old_text and anchors:
            import numpy as np

            texts = [self._plain_sb(m) for m in anchors]
            missing = [
                x for x in dict.fromkeys([*texts, *old_text.values()]) if x not in self._vectors
            ]
            if missing:
                got = yield (self._embed_texts, missing)
                self._vectors.update(zip(missing, got, strict=True))
            olds = list(old_text)
            vecs = np.array([self._vectors[old_text[b]] for b in olds])
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
            woken = [
                unit_of[olds[j]]
                for x in texts
                for j in np.argsort(-(vecs @ np.array(self._vectors[x])))[:2]
            ]
            earlier = list(dict.fromkeys([*woken, *latest[:3]]))
        earlier_texts = [live[u]["summary"] if kind == "t" else old_text[u] for kind, u in earlier]
        return tree, node_of, live, earlier, earlier_texts

    def _stretch(
        self,
        user_id: str,
        scope,
        compiled: dict,
        committed,
        at: datetime,
        *,
        tail: bool = True,
        before_seq: int | None = None,
        open_override: dict | None = None,
        session: str | None = None,
    ):
        """layer2 "stretches" (docs/LCE_FROZEN.md): one call cuts the window's SBs into
        stretches, summarizes the closed ones once, says which earlier stretch one takes up
        again and which steps in progress the person's reports settle. A generator: yields
        its model call as (fn, *args) and gets the result back.
        No links are made here (user 11-11): step 1 wrote each SB's links in its own call;
        a stretch only closes a course and summarizes it.
        ``before_seq`` (backfill): only SBs said before it are seen, and the open stretch is
        ``open_override`` (the one this window sealed) or none - later windows never leak in."""
        lang = (compiled.get("assembly") or {}).get("language") or self.language_of(user_id)
        tree = self.tree_for(scope)
        far = datetime(9999, 1, 1, tzinfo=UTC)
        mine = {m.memory_id for m in committed}
        node_of: dict[str, str] = {}
        for _, node_id, state in tree.nodes(far):
            if state.state_id not in mine:
                node_of.setdefault(state.state_id, node_id)
        if before_seq is not None:
            node_of = {b: n for b, n in node_of.items() if self._first_seq(b) < before_seq}

        known = self.source.threads(user_id)
        live = {t: x for t, x in known.items() if any(m in node_of for m in x["members"])}
        if before_seq is not None:
            live = {t: x for t, x in live.items() if all(m in node_of for m in x["members"])}
            open_t = (open_override or {}).get("thread")
            open_ids = list((open_override or {}).get("members") or ())
            if open_t:
                known.pop(open_t, None)
                live.pop(open_t, None)
        else:
            open_ = [t for t, x in live.items() if not x["summary"]]
            if session is not None:  # side by side: only a stretch of this session carries on
                open_ = [t for t in open_ if self._thread_session(live[t]) == session]
            open_t = max(open_, key=lambda t: live[t]["last_seq"]) if open_ else None
            open_ids = list(live[open_t]["members"]) if open_t else []
        open_mems = [m for b in open_ids if (m := self.core.canonical.get(b)) is not None]
        if not open_mems:
            open_t = None
        open_sbs = [self._stretch_item(m, user_id) for m in open_mems]

        raw_blocks = compiled.get("blocks") or []
        sbs_breaks = [
            bool(raw_blocks[i].get("break")) if i < len(raw_blocks) else False
            for i in range(len(committed))
        ]
        previous = open_mems[-1].provenance.source_refs[-1].session_id if open_mems else None
        session_starts = set()
        for i, memory in enumerate(committed):
            session = memory.provenance.source_refs[0].session_id
            if previous is not None and session != previous:
                session_starts.add(i)
                sbs_breaks[i] = True
            previous = session

        standalone = {}
        closes_singleton = len(open_mems) == 1 and sbs_breaks[0]

        flush_closed = not tail
        ci = self.config.compile_input or {}
        raw_max_open = ci.get("max_open_stretch", 12)
        max_open = int(raw_max_open) if raw_max_open is not None else 0
        split_oversize = bool(ci.get("split_oversize_stretches", False))
        split_max_open = max_open if split_oversize else 0
        if not has_natural_breakpoint(
            sbs_breaks, len(open_sbs), flush_closed=flush_closed, max_open=max_open
        ):
            self.stretch_skipped_no_bp += 1
            if closes_singleton:
                standalone[open_mems[0].memory_id] = open_t
                open_t, open_sbs = None, []
            threads = [None] * len(committed)
            summaries = {}
            for group in carried_stretches(sbs_breaks, len(open_sbs), flush_closed):
                first = group["sbs"][0]
                t = open_t if group["joins_open"] else f"t:{committed[first].memory_id}"
                for i in group["sbs"]:
                    threads[i] = t
                summaries[t] = ""
            return {
                "threads": threads,
                "summaries": summaries,
                "standalone": standalone,
                "origins": {},
                "taken_in": {},
                "language": lang,
                "refs": {},
                "links": "step1",
                "known": (compiled.get("assembly") or {}).get("known", {}),
                "after": [[] for _ in committed],
                "why": [[] for _ in committed],
                "settles": [[] for _ in committed],
                "open_settles": {},
                "candidates": [[] for _ in committed],
                "raw": {},
            }
        if closes_singleton:
            # Still eligible as an independent earlier step, and as the o1 setter in this call.
            known.pop(open_t, None)
            live.pop(open_t, None)
        _, node_of, live, earlier, earlier_texts = yield from self._earlier_candidates(
            scope, user_id, committed, mine, node_of=node_of, known=known, live=live
        )
        dated, progress = yield from self._progress_candidates(
            tree, node_of, [*open_mems, *committed], at=at
        )
        sbs = [self._stretch_item(m, user_id) for m in committed]
        self.stretch_calls += 1
        try:
            got = yield (
                partial(
                    self.compiler.stretches,
                    sbs_breaks=sbs_breaks,
                    session_starts=session_starts,
                    flush_closed=flush_closed,
                    max_open=max_open,
                    split_oversize=split_oversize,
                ),
                lang,
                sbs,
                open_sbs,
                earlier_texts,
                [
                    self._plain_sb(m)
                    for b in progress
                    if (m := self.core.canonical.get(b)) is not None
                ],
            )
        except CompileError as exc:
            if isinstance(exc, CompileTransportError):
                raise CompileTransient(f"stretches: {exc}") from exc
            raise CompileFailed(f"stretches: {exc}") from exc

        refs: dict[str, str] = {}
        # step 1's candidates already hold N1..N<k> (assembly.known); settles' refs are
        # numbered after them, so the two never name different steps by one id
        known = (compiled.get("assembly") or {}).get("known", {})
        base = len(known)

        def ref(block: str) -> str:  # an earlier step, numbered for the tree as settles' N<k>
            key = f"N{base + len(refs) + 1}"
            refs[key] = node_of[block]
            return key

        threads: list[str | None] = [None] * len(committed)
        summaries: dict[str, str] = {}
        origins: dict[str, dict] = {}
        taken_in: dict[str, str] = {}
        omitted_open = [i for i in (got.get("omitted_open") or ()) if 0 <= i < len(open_mems)]
        open_groups = [s for s in got["stretches"] if s.get("open_sbs")]
        open_split = bool(
            open_t
            and (
                omitted_open
                or len(open_groups) > 1
                or (
                    len(open_groups) == 1
                    and len(open_groups[0]["open_sbs"]) < len(open_mems)
                )
            )
        )

        def _fallback_substage_summary(o_idx: list[int], s_idx: list[int]) -> str:
            mems = [open_mems[k] for k in o_idx] + [committed[i] for i in s_idx]
            if not mems:
                return ""
            if len(mems) == 1:
                return self._plain_sb(mems[0])[:300]
            return f"{self._plain_sb(mems[0])[:140]} … {self._plain_sb(mems[-1])[:140]}"

        raw_stretches: list[dict] = list(got["stretches"])
        open_summary_unsplit = got.get("open_summary") or ""
        open_from_unsplit = got.get("open_from")
        if (
            split_max_open > 0
            and not open_split
            and open_t
            and len(open_mems) > split_max_open
            and open_summary_unsplit
        ):
            open_split = True
            raw_stretches = [
                {
                    "sbs": [],
                    "open_sbs": list(range(len(open_mems))),
                    "joins_open": True,
                    "from": open_from_unsplit,
                    "from_prev_substage": False,
                    "closed": True,
                    "summary": open_summary_unsplit,
                },
                *raw_stretches,
            ]
            open_summary_unsplit = ""
            open_from_unsplit = None

        if split_max_open > 0:
            expanded_stretches: list[dict] = []
            for s in raw_stretches:
                o_idx = [i for i in (s.get("open_sbs") or ()) if 0 <= i < len(open_mems)]
                s_idx = list(s["sbs"])
                items = [("o", k) for k in o_idx] + [("s", i) for i in s_idx]
                if len(items) <= split_max_open:
                    expanded_stretches.append(s)
                    continue
                chunks = [
                    items[p : p + split_max_open] for p in range(0, len(items), split_max_open)
                ]
                if any(kind == "o" for chunk in chunks[1:] for kind, _ in chunk) and open_t:
                    open_split = True
                base_summary = str(s.get("summary") or "").strip()
                for ci_idx, chunk in enumerate(chunks):
                    c_o = [k for kind, k in chunk if kind == "o"]
                    c_s = [i for kind, i in chunk if kind == "s"]
                    is_last = ci_idx == len(chunks) - 1
                    c_closed = bool(s.get("closed")) if is_last else True
                    if c_closed:
                        c_summary = base_summary or _fallback_substage_summary(c_o, c_s)
                    else:
                        c_summary = ""
                    expanded_stretches.append(
                        {
                            "sbs": c_s,
                            "open_sbs": c_o,
                            "joins_open": bool(c_o),
                            "from": s["from"] if ci_idx == 0 else None,
                            "from_prev_substage": (
                                bool(s.get("from_prev_substage")) if ci_idx == 0 else True
                            ),
                            "closed": c_closed,
                            "summary": c_summary,
                        }
                    )
            raw_stretches = expanded_stretches

        if open_split:
            for k in omitted_open:
                standalone[open_mems[k].memory_id] = open_t
        kept_open_t = False
        over_cap = split_max_open > 0 and (len(open_sbs) + len(sbs)) > split_max_open
        last_stretch_info: tuple[str, str] | None = (
            (open_t, open_mems[-1].memory_id)
            if (not open_split and open_t and open_mems and open_summary_unsplit)
            else None
        )
        for s in raw_stretches:
            o_idx = [i for i in (s.get("open_sbs") or ()) if 0 <= i < len(open_mems)]
            s_idx = s["sbs"]
            total_len = len(o_idx) + len(s_idx)
            from_prev = bool(s.get("from_prev_substage"))
            if open_split and o_idx:
                if not kept_open_t and total_len >= 2:
                    t = open_t
                    kept_open_t = True
                    if s["from"] is not None:
                        self._record_stretch_origin(
                            earlier, s["from"], t, live, node_of, origins, taken_in
                        )
                    elif from_prev and last_stretch_info is not None and t != last_stretch_info[0]:
                        origins[t] = {
                            "thread": last_stretch_info[0],
                            "step": last_stretch_info[1],
                            "why": "substage_continuation",
                        }
                    for i in s_idx:
                        threads[i] = t
                    summaries[t] = s["summary"]
                    last_mem_id = (
                        committed[s_idx[-1]].memory_id
                        if s_idx
                        else open_mems[o_idx[-1]].memory_id
                    )
                    last_stretch_info = (t, last_mem_id)
                else:
                    for k in o_idx:
                        standalone[open_mems[k].memory_id] = open_t
                    if total_len >= 2 or s["from"] is not None or from_prev:
                        t = f"t:{open_mems[o_idx[0]].memory_id}"
                        for k in o_idx:
                            taken_in[open_mems[k].memory_id] = t
                        if s["from"] is not None:
                            self._record_stretch_origin(
                                earlier, s["from"], t, live, node_of, origins, taken_in
                            )
                        elif (
                            from_prev
                            and last_stretch_info is not None
                            and t != last_stretch_info[0]
                        ):
                            origins[t] = {
                                "thread": last_stretch_info[0],
                                "step": last_stretch_info[1],
                                "why": "substage_continuation",
                            }
                        for i in s_idx:
                            threads[i] = t
                        summaries[t] = s["summary"]
                        last_mem_id = (
                            committed[s_idx[-1]].memory_id
                            if s_idx
                            else open_mems[o_idx[-1]].memory_id
                        )
                        last_stretch_info = (t, last_mem_id)
                continue
            if not s_idx:
                continue
            first = s_idx[0]
            if s["joins_open"] and open_t:
                t = open_t
            else:
                t = f"t:{committed[first].memory_id}"
                if s["from"] is not None:
                    self._record_stretch_origin(
                        earlier, s["from"], t, live, node_of, origins, taken_in
                    )
                elif (
                    last_stretch_info is not None
                    and t != last_stretch_info[0]
                    and (
                        from_prev
                        or (
                            over_cap
                            and not sbs_breaks[first]
                            and first not in session_starts
                        )
                    )
                ):
                    origins[t] = {
                        "thread": last_stretch_info[0],
                        "step": last_stretch_info[1],
                        "why": "substage_continuation",
                    }
            # no links here (user 11-11): step 1 wrote each SB's links; the order inside a
            # stretch is not a link, and "from" is provenance of the summary, not an edge
            for i in s_idx:
                threads[i] = t
            summaries[t] = s["summary"]  # "" while the stretch is still open
            last_stretch_info = (t, committed[s_idx[-1]].memory_id)
        if not open_split and open_t and len(open_mems) > 1 and open_summary_unsplit:
            summaries[open_t] = open_summary_unsplit
            if open_from_unsplit is not None:
                self._record_stretch_origin(
                    earlier, open_from_unsplit, open_t, live, node_of, origins, taken_in
                )
        # a course of one SB that closed and takes nothing up: no stretch, no summary
        for t in [t for t, text_ in summaries.items() if text_ and t != open_t]:
            if threads.count(t) == 1 and t not in origins and t not in taken_in.values():
                threads[threads.index(t)] = None
                del summaries[t]
        settles = [
            [
                ref(progress[k])
                for k in got["settles"].get(i, [])
                if 0 <= k < len(progress) and self._can_settle(committed[i], dated[progress[k]])
            ]
            for i in range(len(committed))
        ]
        open_settles: dict[str, list[str]] = {}
        for idx, ks in (got.get("open_settles") or {}).items():
            if not (0 <= idx < len(open_mems)):
                continue
            setter = open_mems[idx]
            valid = [
                ref(progress[k])
                for k in ks
                if 0 <= k < len(progress) and self._can_settle(setter, dated[progress[k]])
            ]
            if valid:
                open_settles[setter.memory_id] = valid
        if (len(open_mems) == 1 and (closes_singleton or got.get("open_summary"))
                and not any(s["joins_open"] for s in got["stretches"])):
            standalone[open_mems[0].memory_id] = open_t
        return {
            "threads": threads,
            "summaries": summaries,
            "origins": origins,
            "taken_in": taken_in,
            "standalone": standalone,
            "language": lang,
            "refs": refs,
            # the links are step 1's, journaled on the blocks; known maps its N ids to nodes
            "links": "step1",
            "known": (compiled.get("assembly") or {}).get("known", {}),
            "after": [[] for _ in committed],
            "why": [[] for _ in committed],
            "settles": settles,
            "open_settles": open_settles,
            "candidates": [[] for _ in committed],
            "raw": {},
        }

    def _progress_candidates(
        self,
        tree,
        node_of: dict[str, str],
        anchors: list,
        *,
        at: datetime,
        max_woken: int = 12,
        min_vec_sim: float = 0.20,
    ):
        dated = {b: m for b in node_of if (m := self.core.canonical.get(b)) is not None}
        has_clock = hasattr(self, "_timed")
        anchor_end = None
        if has_clock and anchors and all(self._timed(a) for a in anchors):
            ev_times = [t for a in anchors if (t := self._evidence_time(a)) is not None]
            anchor_end = max(ev_times) if ev_times else None
        day = [
            b
            for b in sorted(dated, key=lambda b: (dated[b].occurred_at, b))
            # ahead when said and nothing said since on how it came out: a date that has passed
            # is no evidence that it happened (design 1.3), and the report of how it went is
            # what settles it; future plans stated after a backdated batch are excluded
            if tree.confirmed(node_of[b], at) is False
            and not (
                anchor_end is not None
                and self._timed(dated[b])
                and self._said_at(dated[b]) > anchor_end
            )
        ]
        if len(day) <= 10 and max_woken >= max(0, len(day) - 6):
            return dated, day[-10:]
        if not anchors or max_woken <= 0 or len(day) <= 6:
            return dated, day[-6:]

        old_ids = day[:-6]
        wake_fn = getattr(self, "_matter_text", self._plain_sb)
        lex_fn = getattr(self, "_wake_lex_text", wake_fn)
        anchor_lex = [lex_fn(m) for m in anchors]
        old_lex = {b: lex_fn(dated[b]) for b in old_ids}
        lex_ranked = _rank_entity_lexical(anchor_lex, old_ids, old_lex)

        vec_ranked: list[str] = []
        if self.embedding is not None:
            import numpy as np

            new_texts = [wake_fn(m) for m in anchors]
            old_texts = {b: wake_fn(dated[b]) for b in old_ids}
            missing = [
                x
                for x in dict.fromkeys([*new_texts, *old_texts.values()])
                if x not in self._vectors
            ]
            if missing:
                got = yield (self._embed_texts, missing)
                self._vectors.update(zip(missing, got, strict=True))

            def _unit(rows):
                mat = np.asarray(rows, dtype=float)
                return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)

            q_valid = [x for x in new_texts if x in self._vectors]
            if q_valid:
                q_mat = _unit([self._vectors[x] for x in q_valid])
                o_mat = _unit([self._vectors[old_texts[b]] for b in old_ids])
                sims = q_mat @ o_mat.T
                orders = [
                    [int(j) for j in np.argsort(-row) if float(row[j]) >= min_vec_sim]
                    for row in sims
                ]
                max_depth = max((len(r) for r in orders), default=0)
                seen_vec: set[str] = set()
                for rank in range(max_depth):
                    for row_order in orders:
                        if rank < len(row_order):
                            cand = old_ids[row_order[rank]]
                            if cand not in seen_vec:
                                seen_vec.add(cand)
                                vec_ranked.append(cand)

        if self.embedding is None:
            woken_list = lex_ranked[:max_woken]
        else:
            k_lex = min(max(2, max_woken // 3), max_woken) if max_woken >= 4 else 1
            k_vec = max(0, max_woken - k_lex)
            woken_list = list(vec_ranked[:k_vec])
            woken_set = set(woken_list)
            for b in lex_ranked:
                if len(woken_list) >= k_vec + k_lex:
                    break
                if b not in woken_set:
                    woken_set.add(b)
                    woken_list.append(b)
            for pool_extra in (vec_ranked[k_vec:], lex_ranked):
                for b in pool_extra:
                    if len(woken_list) >= max_woken:
                        break
                    if b not in woken_set:
                        woken_set.add(b)
                        woken_list.append(b)

        woken = set(woken_list)
        recent = set(day[-6:])
        progress = [b for b in day if b in woken or b in recent]
        return dated, progress

    def _grow_moves(
        self, scope, blocks, committed, placement: dict, at: datetime, *, open_refs, first_at,
    ) -> None:
        """Placement "moves": every SB becomes a step; its links are step 1's (user 11-11),
        carried on the compiled blocks. An SB with no links stands alone - nothing joins it
        to its neighbour by default. Older journals carry placement's "after" instead."""
        from mr_mem.lce.path_a import Attachment, BlockLines

        after, settles = placement.get("after", []), placement.get("settles", [])
        step1_links = placement.get("links") == "step1"
        refs_map = {**placement.get("refs", {}), **placement.get("known", {})}
        tree = self.tree_for(scope)
        known_steps: dict[str, object] = {}
        if step1_links:  # N id -> the step's memory, for the fork-copy check below
            lines_store = tree.lines
            for ref, node in placement.get("known", {}).items():
                if not ref.startswith("N"):
                    continue
                try:
                    known_steps[ref] = self.core.canonical.get(lines_store.get_node(node).block_id)
                except KeyError:  # a stale mapping never breaks the compile
                    continue
        lines = []
        updates = {}
        # Step 2 numbers its own IN PROGRESS list. Only resolved SB ids can be merged.
        stretch_refs = placement.get("refs", {}) if step1_links else refs_map

        def stretch_targets(refs, before):
            for ref in refs:
                if ref.startswith("b") and ref[1:].isdecimal() and 0 < int(ref[1:]) <= before:
                    yield committed[int(ref[1:]) - 1].memory_id
                elif ref in stretch_refs:
                    try:
                        yield tree.lines.get_node(stretch_refs[ref]).block_id
                    except KeyError:
                        continue

        for i, (block, memory) in enumerate(zip(blocks, committed, strict=True)):
            happened = block.lines[0].committed if block.lines else True
            # new compiles: only step 1's links, empty means alone; older journals: placement's
            refs = list(block.after) if step1_links else list(after[i] if i < len(after) else [])
            if step1_links:  # fork copies are one step, never a succession (user 11-11)
                kept = []
                for r in refs:
                    if r.startswith("b") and r[1:].isdigit() and 0 < int(r[1:]) <= len(committed):
                        # same window: each SB by its own sources (two SBs of one window are
                        # distinct steps unless they really share most of their messages)
                        target = committed[int(r[1:]) - 1]
                        a, b = self._step_keys(memory), self._step_keys(target)
                    else:
                        # an earlier window's step: compared by whole windows, for the copies
                        # of a forked history are compiled window by window
                        target = known_steps.get(r)
                        a, b = self._fork_keys(memory), (
                            None if target is None else self._fork_keys(target)
                        )
                    if (
                        target is not None
                        # copies come from forked sessions: two SBs of one session (paragraphs
                        # of one message can go to different SBs) are never one step
                        and target.provenance.source_refs[0].session_id
                        != memory.provenance.source_refs[0].session_id
                        and self._same_step({"keys": a}, {"keys": b})
                    ):
                        log.info(
                            "link dropped, fork copies of one step: %s -> %s", memory.memory_id, r
                        )
                        continue
                    if (
                        target is not None
                        and not r.startswith("b")
                        and self._said_after(target, memory)
                    ):  # a candidate said after this SB (the window spans a fork's start)
                        log.info("link dropped, step said later: %s -> %s", memory.memory_id, r)
                        continue
                    kept.append(r)
                refs = kept
            part = f"b{block.under + 1}" if block.under is not None and block.under != i else None
            if part is not None:  # what step 1 put it under, in the words: it is a part of that
                refs = [part] + [r for r in refs if r != part]
            refs = refs or [None]
            targets = set(stretch_targets(settles[i], i)) if i < len(settles) else set()
            for r in block.settles:
                if r.startswith("b") and r[1:].isdecimal() and 0 < int(r[1:]) <= i:
                    j = int(r[1:]) - 1
                    if blocks[j].lines and not blocks[j].lines[0].committed:
                        targets.add(committed[j].memory_id)
                elif (prior := known_steps.get(r)) is not None:
                    pending = (
                        r in open_refs
                        if open_refs is not None
                        else tree.tense.confirmed(prior.memory_id, first_at) is False
                    )
                    if pending:
                        targets.add(prior.memory_id)
            for r in block.updates:
                if r.startswith("b") and r[1:].isdecimal() and 0 < int(r[1:]) <= i:
                    targets.add(committed[int(r[1:]) - 1].memory_id)
                elif (prior := known_steps.get(r)) is not None:
                    targets.add(prior.memory_id)
            if targets:
                updates[memory.memory_id] = targets
            lines.append(
                BlockLines(
                    memory.memory_id,
                    tuple(
                        Attachment(None, r, happened, None, part=r is not None and r == part)
                        for r in refs
                    ),
                )
            )
        result = tree.apply(lines, refs_map, at, open_matters=False)
        if result.failures:  # a refused relation never loses a Block; counted, logged
            self.tree_failures.extend(result.failures)
            log.warning("Path A relation(s) refused: %s", "; ".join(result.failures)[:500])
        for by_id, s_refs in (placement.get("open_settles") or {}).items():
            updates.setdefault(by_id, set()).update(stretch_targets(s_refs, 0))
        for by_id, targets in updates.items():
            setter = self.core.canonical.get(by_id)
            if setter is not None and setter.scope == scope:
                self._settle_updates(tree, setter, targets, fallback_at=at)
        self._apply_forgets_and_reaffirmations(
            tree, scope, blocks, committed, known_steps, fallback_at=at
        )

    def _has_human_own_source(self, memory) -> bool:
        own = (self._pointers.get(memory.memory_id) or {}).get("own")
        return any(
            (own is None or (r.record_id in own and own[r.record_id] != []))
            and (m := self.source.message_by_record(r.record_id)) is not None
            and m.role == "user"
            for r in memory.provenance.source_refs
        )

    def _apply_forgets_and_reaffirmations(
        self, tree, scope, blocks, committed, known_steps: dict, *, fallback_at: datetime
    ) -> None:
        """Apply explicit `forgets` via canonical ARCHIVED lifecycle + TenseStore.forgotten,
        and restore ARCHIVED forgotten memories if a later human non-forget statement reaffirms."""
        from mr_mem_aml import line_read

        lifecycle_changed: list[str] = []
        for i, (block, memory) in enumerate(zip(blocks, committed, strict=True)):
            if not block.forgets:
                continue
            attrs = dict(memory.attributes)
            if not allows_settlement(attrs.get("holder", ""), attrs.get("stance", "")):
                continue
            if not self._has_human_own_source(memory):
                continue
            forget_at = (
                self._evidence_time(memory)
                or max(
                    (r.occurred_at for r in memory.provenance.source_refs),
                    default=fallback_at,
                )
            )
            if forget_at.tzinfo is None:
                forget_at = forget_at.replace(tzinfo=UTC)
            for ref in block.forgets:
                target_mem = None
                if ref.startswith("b") and ref[1:].isdecimal() and 0 < int(ref[1:]) <= i:
                    target_mem = committed[int(ref[1:]) - 1]
                elif (prior := known_steps.get(ref)) is not None:
                    target_mem = prior
                if (
                    target_mem is None
                    or target_mem.scope != scope
                    or target_mem.memory_id == memory.memory_id
                ):
                    continue
                if not self._can_settle(memory, target_mem):
                    self.tree_failures.append(
                        f"{memory.memory_id}: refused backdated forget {target_mem.memory_id}"
                    )
                    continue
                fresh = self.core.canonical.get(target_mem.memory_id)
                if fresh is not None and fresh.lifecycle is not MemoryLifecycle.ARCHIVED:
                    with self.core.canonical._transaction():
                        self.core.canonical._set_lifecycle(
                            fresh, MemoryLifecycle.ARCHIVED, at=forget_at
                        )
                    lifecycle_changed.append(fresh.memory_id)
                tree.tense.forget(target_mem.memory_id, at=forget_at, by=memory.memory_id)

        # Reaffirmation restore: a later non-forget human SB referencing or clearly reaffirming a
        # forgotten memory restores it to ACTIVE.
        edges = tree.tense.forgotten_edges()
        if edges:
            def _subst(txt: str) -> set[str]:
                return {
                    t
                    for t in lexical_tokens(txt)
                    if len(t) > 1 and t not in line_read._FORGET_META_WORDS
                }

            for block, memory in zip(blocks, committed, strict=True):
                if block.forgets:
                    continue
                first_line = memory.content.split("\n")[0]
                if line_read.FORGOT.search(first_line):
                    continue
                attrs = dict(memory.attributes)
                if not allows_settlement(attrs.get("holder", ""), attrs.get("stance", "")):
                    continue
                if not self._has_human_own_source(memory):
                    continue
                mem_wake_text = self._wake_lex_text(memory)
                mem_toks = _subst(mem_wake_text)
                ptr = self._pointers.get(memory.memory_id) or {}
                own_map = ptr.get("own") if isinstance(ptr.get("own"), dict) else None
                is_chars = bool(ptr.get("chars"))
                for sr in memory.provenance.source_refs:
                    m_raw = self.source.message_by_record(sr.record_id)
                    if m_raw is None or m_raw.role != "user":
                        continue
                    if own_map is not None:
                        if sr.record_id not in own_map:
                            continue
                        own_sp = own_map[sr.record_id]
                        if own_sp == []:
                            continue
                        if is_chars and own_sp is not None:
                            spans = [
                                [int(x[0]), int(x[1])]
                                for x in own_sp
                                if isinstance(x, list | tuple) and len(x) == 2
                            ]
                            if spans:
                                mem_toks |= _subst(line_read.cut_chars(m_raw.content, spans))
                            continue
                    mem_toks |= _subst(m_raw.content)
                reaffirm_at = (
                    self._evidence_time(memory)
                    or max(
                        (r.occurred_at for r in memory.provenance.source_refs),
                        default=fallback_at,
                    )
                )
                if reaffirm_at.tzinfo is None:
                    reaffirm_at = reaffirm_at.replace(tzinfo=UTC)
                for f_mid, f_at_iso, by_mid in list(edges):
                    if f_mid == memory.memory_id or by_mid == memory.memory_id:
                        continue
                    f_mem = self.core.canonical.get(f_mid)
                    if f_mem is None or f_mem.scope != scope:
                        continue
                    by_mem = self.core.canonical.get(by_mid) if by_mid else None
                    if by_mem is not None and not self._said_after(memory, by_mem):
                        continue
                    try:
                        f_dt = datetime.fromisoformat(f_at_iso)
                        if f_dt.tzinfo is None:
                            f_dt = f_dt.replace(tzinfo=UTC)
                        if reaffirm_at <= f_dt and by_mem is None:
                            continue
                    except ValueError:
                        pass
                    f_wake_text = self._wake_lex_text(f_mem)
                    f_toks = _subst(f_wake_text)
                    shared = f_toks & mem_toks
                    is_match = False
                    if len(f_toks) >= 2:
                        ratio = len(shared) / len(f_toks)
                        is_match = (len(shared) >= 2 and ratio >= 0.70) or (
                            len(shared) >= 6 and ratio >= 0.55
                        )
                    elif len(f_toks) == 1:
                        single = next(iter(f_toks))
                        is_long_cjk = len(single) >= 2 and any(ord(c) > 127 for c in single)
                        is_match = (len(single) >= 4 or is_long_cjk) and single in mem_toks
                    if is_match and self.embedding is not None:
                        import numpy as np

                        v_new = np.asarray(self._embed_cached(mem_wake_text), dtype=float)
                        v_f = np.asarray(self._embed_cached(f_wake_text), dtype=float)
                        denom = float(np.linalg.norm(v_new) * np.linalg.norm(v_f))
                        sim = float(v_new @ v_f) / denom if denom > 0.0 else 0.0
                        if sim < 0.68:
                            is_match = False
                    if is_match:
                        if f_mem.lifecycle is not MemoryLifecycle.ACTIVE:
                            with self.core.canonical._transaction():
                                self.core.canonical._set_lifecycle(
                                    f_mem, MemoryLifecycle.ACTIVE, at=reaffirm_at
                                )
                            lifecycle_changed.append(f_mid)
                        tree.tense.unforget(f_mid, at=max(reaffirm_at, memory.known_at))
        if lifecycle_changed:
            self._bump_generation(scope.user_id)
            if self.index is not None:
                self._project(lifecycle_changed, scope=scope)

    def _settle_updates(self, tree, setter, targets, *, fallback_at=None):
        attrs = dict(setter.attributes)
        if not allows_settlement(attrs.get("holder", ""), attrs.get("stance", "")):
            return
        refs = setter.provenance.source_refs
        own = (self._pointers.get(setter.memory_id) or {}).get("own")
        if not any(
            (own is None or (r.record_id in own and own[r.record_id] != []))
            and (m := self.source.message_by_record(r.record_id)) is not None
            and m.role == "user"
            for r in refs
        ):
            return
        for target_id in targets:
            target = self.core.canonical.get(target_id)
            if target is None or target.scope != setter.scope or target_id == setter.memory_id:
                continue
            if not self._can_settle(setter, target):
                self.tree_failures.append(
                    f"{setter.memory_id}: refused backdated settle {target_id}"
                )
                continue
            same_session = target.provenance.source_refs[0].session_id == refs[0].session_id
            if not same_session and self._same_step(
                {"keys": self._fork_keys(target)},
                {"keys": self._fork_keys(setter)},
            ):
                continue
            if not tree.settle(target_id, by=setter, fallback_at=fallback_at):
                self.tree_failures.append(
                    f"{setter.memory_id}: refused backdated settle {target_id}"
                )

    def close_open_stretches(self, user_id: str):
        """Finalize already-compiled members. No raw window or new SB is created."""
        scope = user_scope(user_id)
        for thread, group in self.source.threads(user_id).items():
            if group["summary"]:
                continue
            ids = group["members"]
            last = group["last_seq"]
            receipt = f"archive:{thread}:{last}"
            if len(ids) == 1:
                self.source.put_threads(user_id, receipt, last, {}, {}, standalone={ids[0]: thread})
            else:
                memories = [self.core.canonical.get(b) for b in ids]
                if any(m is None for m in memories):
                    raise CompileFailed("cannot close a stretch with an unavailable member")
                tree, node_of, live, earlier, earlier_texts = yield from self._earlier_candidates(
                    scope, user_id, memories, set(ids)
                )
                far = datetime(9999, 1, 1, tzinfo=UTC)
                all_nodes = dict(node_of)
                for _, nid, st in tree.nodes(far):
                    all_nodes.setdefault(st.state_id, nid)
                at_close = max(
                    (r.occurred_at for m in memories for r in m.provenance.source_refs),
                    default=self._clock.now(),
                )
                _, progress = yield from self._progress_candidates(
                    tree, all_nodes, memories, at=at_close
                )
                opened = [self._stretch_item(m, user_id) for m in memories]
                self.stretch_calls += 1
                try:
                    result = yield (
                        partial(self.compiler.stretches, flush_closed=True),
                        self.language_of(user_id),
                        [],
                        opened,
                        earlier_texts,
                        [
                            self._plain_sb(m)
                            for b in progress
                            if (m := self.core.canonical.get(b)) is not None
                        ],
                    )
                except CompileError as exc:
                    raise CompileFailed(f"archive stretch: {exc}") from exc
                for idx, ks in (result.get("open_settles") or {}).items():
                    if not (0 <= idx < len(memories)):
                        continue
                    setter = memories[idx]
                    self._settle_updates(
                        tree,
                        setter,
                        {progress[k] for k in ks if 0 <= k < len(progress)},
                        fallback_at=at_close,
                    )
                origins, taken_in, standalone_close, summaries_close = {}, {}, {}, {}
                omitted_close = [
                    i for i in (result.get("omitted_open") or ()) if 0 <= i < len(memories)
                ]
                open_groups = [s for s in result.get("stretches", ()) if s.get("open_sbs")]
                if omitted_close or len(open_groups) > 1 or (
                    len(open_groups) == 1 and len(open_groups[0]["open_sbs"]) < len(memories)
                ):
                    for k in omitted_close:
                        standalone_close[memories[k].memory_id] = thread
                    kept_primary = False
                    for s in open_groups:
                        o_idx = [i for i in s["open_sbs"] if 0 <= i < len(memories)]
                        if not kept_primary and len(o_idx) >= 2:
                            t = thread
                            kept_primary = True
                        else:
                            for k in o_idx:
                                standalone_close[memories[k].memory_id] = thread
                            if len(o_idx) < 2 and s["from"] is None:
                                continue
                            t = f"t:{memories[o_idx[0]].memory_id}"
                            for k in o_idx:
                                taken_in[memories[k].memory_id] = t
                        if s["from"] is not None:
                            self._record_stretch_origin(
                                earlier, s["from"], t, live, node_of, origins, taken_in
                            )
                        summaries_close[t] = s["summary"]
                    self.source.put_threads(
                        user_id,
                        receipt,
                        last,
                        taken_in,
                        summaries_close,
                        origins,
                        standalone=standalone_close,
                    )
                    summary_texts = [s for s in summaries_close.values() if s]
                else:
                    if result.get("open_from") is not None:
                        self._record_stretch_origin(
                            earlier, result["open_from"], thread, live, node_of, origins, taken_in
                        )
                    summary = result["open_summary"]
                    self.source.put_threads(
                        user_id, receipt, last, taken_in, {thread: summary}, origins
                    )
                    summary_texts = [summary] if summary else []
                if self.embedding is not None:
                    missing = [s for s in summary_texts if s not in self._vectors]
                    if missing:
                        try:
                            got = yield (self._embed_texts, missing)
                            self._vectors.update(zip(missing, got, strict=True))
                        except Exception as exc:  # noqa: BLE001 - a Search embeds it itself, slower
                            log.warning(
                                "stretch vector for %s not prefetched: %s",
                                thread,
                                sanitize_log_text(exc, limit=200),
                            )
            self._bump_generation(user_id)

    def flush(self, user_id: str | None = None) -> dict:
        """Compile what is left of every user's history (or only ``user_id``'s), tail
        included."""
        windows = 0
        for user in [user_id] if user_id else self.source.users_to_flush():
            while (job := self._window_job(user, final=True)) is not None:
                self.finish_add(job, self.compile_job(job))
                windows += 1
            self._drive_steps(self.close_open_stretches(user))
            if self.index is not None:
                self.index.retry_pending_logic(user_scope(user))
        return {"status": "ok", "windows": windows}

    # -- backfill of deferred windows ---------------------------------------

    def backfill(
        self, *, compiler: SemanticCompiler | None = None, user_id: str | None = None
    ) -> dict:
        """Recompile the deferred windows, oldest first, optionally with another compiler (a
        stronger or unmoderated one). Each sees only what was said before it: a window behind
        later ones never takes them in. Done windows are marked 'done'."""
        saved = self.compiler
        if compiler is not None:
            self.compiler = compiler
        done, still = [], []
        try:
            for wid, user, first, last, compiled in self.source.deferred_windows(user_id):
                try:
                    ok = self._backfill_window(wid, user, first, last, compiled)
                except CompileFailed as exc:
                    log.warning(
                        "backfill of %s failed: %s", wid, sanitize_log_text(exc, limit=300)
                    )
                    ok = False
                (done if ok else still).append(wid)
        finally:
            self.compiler = saved
        return {"status": "ok", "done": done, "deferred": still}

    def _backfill_window(self, wid: str, user: str, first: int, last: int, compiled: dict) -> bool:
        scope = user_scope(user)
        messages = self.source.messages_between(user, first, last)
        seqs = self.source.seqs_between(user, first, last)
        if not messages:
            return False
        placement = compiled.get("placement") or {}
        if placement.get("degraded_stretch"):  # step 1 stands: only step 2 again
            self._pending_known_nodes = (compiled.get("assembly") or {}).get("known")
            try:
                committed = self._admit(scope, wid, blocks_from_json(compiled))
            finally:
                self._pending_known_nodes = None
            at = max(m.occurred_at for m in messages)
            sealed = [s for s in placement.get("sealed") or () if s.get("kind") == "summary"]
            new = self._drive_steps(
                self._stretch(
                    user, scope, compiled, committed, at, tail=False, before_seq=first,
                    open_override=sealed[-1] if sealed else None,
                )
            )
            self.source.put_threads(
                user,
                f"backfill:{wid}",
                last,
                {
                    **new.get("taken_in", {}),
                    **{m.memory_id: t for m, t in zip(committed, new["threads"], strict=True) if t},
                },
                new.get("summaries", {}),
                new.get("origins", {}),
                standalone=new.get("standalone", {}),
            )
            tree = self.tree_for(scope)
            refs = new.get("refs", {})

            def targets(rs):
                out = set()
                for r in rs:
                    try:
                        out.add(tree.lines.get_node(refs[r]).block_id)
                    except KeyError:
                        continue
                return out

            for memory, rs in zip(committed, new.get("settles") or (), strict=False):
                if rs:
                    self._settle_updates(tree, memory, targets(rs), fallback_at=at)
            for by_id, rs in (new.get("open_settles") or {}).items():
                setter = self.core.canonical.get(by_id)
                if setter is not None:
                    self._settle_updates(tree, setter, targets(rs), fallback_at=at)
            compiled = {k: v for k, v in compiled.items() if k != "deferred_reason"}
            compiled["placement"] = {**new, "backfilled": True}
            self.source.update_window_json(wid, compiled)
            self.source.set_window_done(wid)
            self._bump_generation(user)
            return True
        # step 1 was deferred: its messages again, step 1 + a self-contained step 2
        request = {"request_id": None, "user_id": user, "session_id": None}
        known = {
            "language": self.language_of(user),
            "link_pool": self._link_pool(user, scope, messages),
        }
        job = AddJob(
            request, messages, self._context(messages[0]), known, None,
            (wid, seqs, False), archive=True, backfill=True,
        )
        fresh = self.compile_job(job)
        if fresh.get("deferred_reason"):
            return False
        self.source.replace_window(wid, fresh)
        self.finish_add(job, fresh)
        state = self.source.window(wid)
        return state is not None and state[0] == "done"

    # -- Search ---------------------------------------------------------

    def search(
        self,
        payload: object,
        *,
        mode: str | None = None,
        policy_profile: str | None = None,
    ) -> dict:
        if not isinstance(payload, dict):
            raise InvalidRequest("JSON object required")
        effective_policy_profile = (
            self.config.policy_profile if policy_profile is None else policy_profile
        )
        if effective_policy_profile not in POLICY_PROFILES:
            raise InvalidRequest(
                "policy_profile must be 'aml_benchmark' or 'production_assistant'"
            )
        query, user_id = payload.get("query"), payload.get("user_id")
        if not isinstance(query, str) or not query.strip():
            raise InvalidRequest("query must be a nonempty string")
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        options = payload.get("options")
        if options is not None and not isinstance(options, list):
            raise InvalidRequest("options must be a list when present")
        top_k = payload.get("top_k", 100)
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise InvalidRequest("top_k must be an integer in [1, 100]")
        profile = payload.get("profile")
        if profile is not None and profile not in ("compact", "aml", "elastic"):
            raise InvalidRequest("profile must be 'compact', 'aml' or 'elastic'")
        max_tokens = payload.get("max_tokens")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
            raise InvalidRequest("max_tokens must be a positive integer")
        include_standing = payload.get("include_standing", True)
        if type(include_standing) is not bool:
            raise InvalidRequest("include_standing must be a boolean")
        readout_tokens = payload.get("readout_tokens")
        if readout_tokens is not None and (
            type(readout_tokens) is not int or readout_tokens < 0
        ):
            raise InvalidRequest("readout_tokens must be a non-negative integer")
        raw_as_of = payload.get("as_of")
        cutoff = None if raw_as_of is None else _parse_as_of(raw_as_of)
        policy_overrides: dict = {}
        if not include_standing:
            policy_overrides["standing_mode"] = "off"
        if max_tokens is not None:
            policy_overrides["readout_tokens"] = max_tokens
        if readout_tokens is not None:
            policy_overrides["readout_tokens"] = readout_tokens
        selected = mode or self.config.search_mode
        if selected not in ("path_a", "baseline"):
            raise InvalidRequest("mode must be path_a or baseline")
        scope = user_scope(user_id)
        text = query.strip()
        if self.config.append_options and options:
            text = text + "\n" + "\n".join(str(o) for o in options)
        if selected == "path_a" and self.config.line_read is not None:
            data = [
                {
                    "id": item["id"],
                    "content": item["content"],
                    "score": item["score"],
                    **(
                        {"created_at": item["occurred_at"].isoformat()}
                        if item["occurred_at"]
                        else {}
                    ),
                }
                for item in _within(
                    [
                        i
                        for i in self._line_read(
                            scope,
                            user_id.strip(),
                            text[:4096],
                            single_item=top_k == 1,
                            profile=profile,
                            policy_overrides=policy_overrides or None,
                            cutoff=cutoff,
                            policy_profile=effective_policy_profile,
                        )
                        if i["content"].strip()
                    ],
                    # a decision note is fitted in by RuntimeHost.search only when there is
                    # one (a slot kept always left top_k=1 with nothing)
                    top_k,
                )
            ]
            if effective_policy_profile == "production_assistant":
                data = self._apply_production_policy(
                    scope, user_id.strip(), text[:4096], data, cutoff=cutoff
                )
            return {"data": data}
        cctx = (
            self._cutoff_context(scope, user_id.strip(), cutoff)
            if cutoff is not None
            else None
        )
        visible_records = None if cctx is None else cctx["visible_records"]
        active_at_cutoff = None if cctx is None else cctx["active_ids"]
        hard_isolation = bool(
            effective_policy_profile == "production_assistant"
            or (self.config.line_read or {}).get("hard_forget_isolation")
        )
        sealed_blocks, sealed_records = self._sealed_targets(
            scope,
            user_id.strip(),
            text[:4096],
            cutoff=cutoff,
            cctx=cctx,
            hard_isolation=hard_isolation,
        )
        if active_at_cutoff is not None:
            effective_allowed_ids: set[str] | None = set(active_at_cutoff) - set(sealed_blocks)
        elif sealed_blocks:
            effective_allowed_ids = {
                m.memory_id
                for m in self.core.canonical.load_all()
                if m.scope == scope
                and m.lifecycle is MemoryLifecycle.ACTIVE
                and m.memory_id not in sealed_blocks
            }
        else:
            effective_allowed_ids = None
        raw_search = None
        if self.raw is not None:
            raw, source = self.raw, self.source

            def raw_search(scope, q, limit):
                if visible_records is None and not sealed_records:
                    hits = raw.search(scope.user_id or "", q, limit)
                else:
                    hits = raw.search(
                        scope.user_id or "",
                        q,
                        limit,
                        allow=lambda u: (
                            (visible_records is None or u.record_id in visible_records)
                            and u.record_id not in sealed_records
                        ),
                    )
                return [
                    RawHit(
                        u.unit_id,
                        u.text,
                        score,
                        u.occurred_at if source.time_given(u.record_id) else None,
                        (u.record_id,),
                    )
                    for u, score in hits
                ]

        if visible_records is None and not sealed_records:
            render_source = self.source.render
        else:

            def render_source(ref):
                if ref.record_id in sealed_records:
                    return None
                if visible_records is not None and ref.record_id not in visible_records:
                    return None
                return self.source.render(ref)

        def blocks_for_record(record_id: str):
            if record_id in sealed_records:
                return ()
            if visible_records is not None and record_id not in visible_records:
                return ()
            blocks = self._blocks_by_record.get(record_id, ())
            if effective_allowed_ids is not None:
                return tuple(b for b in blocks if b in effective_allowed_ids)
            return blocks

        if raw_search is not None:
            retrieval = None
        elif cutoff is not None:
            retrieval = self._as_of_retrieval(scope, effective_allowed_ids or set())
        else:
            retrieval = self._retrieval()
        reader = PathAReader(
            canonical_path=self.canonical_path,
            retrieval=retrieval,
            lce=None,
            policy=self.config.read_policy,
            render_source=render_source,
            embed=None if self.embedding is None else self._embed_cached,
            raw_search=raw_search,
            blocks_for_record=blocks_for_record,
            evidence_time=self._evidence_time,
        )
        items = reader.search(
            scope,
            text[:4096],
            limit=top_k,
            mode=selected,
            allowed_memory_ids=effective_allowed_ids,
        )
        data = [
            {
                "id": item.item_id,
                "content": item.content,
                "score": item.score,
                **({"created_at": item.occurred_at.isoformat()} if item.occurred_at else {}),
            }
            for item in items[:top_k]
            if item.content.strip()
        ]
        if effective_policy_profile == "production_assistant":
            data = self._apply_production_policy(
                scope, user_id.strip(), text[:4096], data, cutoff=cutoff
            )
        return {"data": data}

    def _query_hit_forgotten(
        self,
        scope: Scope,
        user_id: str,
        query: str,
        *,
        cutoff: datetime | None = None,
    ) -> bool:
        """Return True iff the query matches a forgotten/sealed memory or directive."""
        from mr_mem_aml import line_read

        cctx = self._cutoff_context(scope, user_id, cutoff) if cutoff is not None else None
        fns = self._read_fns(scope, user_id, query, cutoff=cutoff, cctx=cctx)
        all_records = (
            list(cctx["visible_records"])
            if cctx is not None
            else [m.record_id for m in self.source.messages_between(user_id, 0, 2**62)]
        )
        standing = list(fns["standing"])
        all_blocks = list(fns["all_blocks"])
        explicit_forgotten = list(fns["explicit_forgotten"])
        if not (standing or explicit_forgotten or all_blocks):
            return False

        sealed_blocks, sealed_records = line_read.forgotten_targets(
            standing,
            all_blocks,
            all_records,
            step=fns["step"],
            sources=fns["sources"],
            pointers=fns["pointers"],
            message=fns["message"],
            blocks_of=fns["blocks_of"],
            similarity=fns["similarity"] if self.embedding is not None else None,
            explicit_forgotten=explicit_forgotten,
            hard_isolation=True,
            embed_text=fns["embed_text"],
            matter_text=fns["matter_text"],
            all_records=all_records,
            parents=fns["parents"],
            threads=fns["threads"],
        )
        standing_set = set(standing)
        explicit_targets = {t for t, _ in explicit_forgotten if t}
        explicit_bys = {by for _, by in explicit_forgotten if by}
        forget_sbs = {
            b
            for b in dict.fromkeys([*standing, *all_blocks, *explicit_bys])
            if (
                b in explicit_bys
                or (
                    (st := fns["step"](b)) is not None
                    and st.text
                    and line_read._is_forget_directive_sb(
                        st.text, is_standing=(b in standing_set)
                    )
                )
            )
        }
        check_blocks = set(sealed_blocks) | explicit_targets | forget_sbs
        if not check_blocks and not sealed_records:
            return False

        if self.raw is not None and sealed_records:
            visible = None if cctx is None else cctx["visible_records"]
            pre_hits = (
                self.raw.search(user_id, query, 20)
                if visible is None
                else self.raw.search(
                    user_id, query, 20, allow=lambda u: u.record_id in visible
                )
            )
            if any(u.record_id in sealed_records for u, _ in pre_hits):
                return True

        q_toks = line_read.substantive_query_tokens(query, stem_only=False)
        if not q_toks:
            q_toks = {
                t
                for t in lexical_tokens(query)
                if len(t) > 1 and t not in line_read._FORGET_META_WORDS
            }
        if q_toks:
            for b in check_blocks:
                st = fns["step"](b)
                b_text = st.text if st is not None else ""
                if not b_text:
                    mem = self.core.canonical.get(b)
                    b_text = mem.content if mem is not None else ""
                if not b_text:
                    continue
                b_toks = {
                    t
                    for t in lexical_tokens(b_text)
                    if len(t) > 1 and t not in line_read._FORGET_META_WORDS
                }
                if q_toks & b_toks:
                    return True
            for r in sealed_records:
                msg = self.source.message_by_record(r)
                if msg is None or not msg.content:
                    continue
                r_toks = {
                    t
                    for t in lexical_tokens(msg.content)
                    if len(t) > 1 and t not in line_read._FORGET_META_WORDS
                }
                if q_toks & r_toks:
                    return True

        if self.embedding is not None and check_blocks:
            q_vec = self._embed_cached(query)
            q_norm = math.sqrt(sum(x * x for x in q_vec))
            if q_norm > 0.0:
                for b in check_blocks:
                    b_text = fns["matter_text"](b)
                    if not b_text:
                        st = fns["step"](b)
                        b_text = st.text if st is not None else ""
                    if not b_text:
                        continue
                    b_vec = self._embed_cached(b_text)
                    b_norm = math.sqrt(sum(x * x for x in b_vec))
                    if b_norm > 0.0:
                        cos = sum(x * y for x, y in zip(q_vec, b_vec, strict=False)) / (
                            q_norm * b_norm
                        )
                        if cos >= 0.45:
                            return True
        return False

    def _apply_production_policy(
        self,
        scope: Scope,
        user_id: str,
        query: str,
        data: list[dict],
        *,
        cutoff: datetime | None = None,
    ) -> list[dict]:
        """Production assistant policy: inject zero-leakage tombstone or no-evidence status
        when effective business evidence is empty; leave non-empty evidence untouched."""
        if any(item.get("id") not in ("standing", "decision-note") for item in data):
            return data
        from mr_mem_aml import line_read
        from mr_mem_aml.moves import _CJK, _WORD

        cjk = len(_CJK.findall(query))
        words = len(_WORD.findall(query))
        if cjk or words:
            lang = "zh" if cjk and cjk >= words else "en"
        else:
            lang = self.language_of(user_id)
        if self._query_hit_forgotten(scope, user_id, query, cutoff=cutoff):
            return [*data, line_read.policy_meta_item("forgotten_tombstone", lang)]
        return [*data, line_read.policy_meta_item("no_recorded_evidence", lang)]

    def discover_logic(self, payload: object) -> dict:
        """Discover cross-domain underlying logic bridges or query-seeded logic resonances.

        - Without `query`: scans the user's dual-subspace point cloud (0 LLM calls) for pairs of
          SBs from different stretches whose `V_logic` aligns while `V_matter` stays distinct.
        - With `query`: ranks SBs by `V_logic` similarity to `query` alongside `V_matter` distance.
        """
        import numpy as np

        from mr_mem_aml.pathb import cross_domain_logic_pairs

        if not isinstance(payload, dict):
            raise InvalidRequest("JSON object required")
        user_id = payload.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        user_id = user_id.strip()
        query = payload.get("query")
        if query is not None and not isinstance(query, str):
            raise InvalidRequest("query must be a string when present")
        top_k = payload.get("top_k", 10)
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise InvalidRequest("top_k must be an integer in [1, 100]")
        min_logic_sim = payload.get("min_logic_sim", 0.38)
        max_matter_sim = payload.get("max_matter_sim", 0.58)
        if not isinstance(min_logic_sim, int | float) or isinstance(min_logic_sim, bool):
            raise InvalidRequest("min_logic_sim must be numeric")
        if not isinstance(max_matter_sim, int | float) or isinstance(max_matter_sim, bool):
            raise InvalidRequest("max_matter_sim must be numeric")
        if self.index is None or self.embedding is None:
            return {"mode": "query" if (query and query.strip()) else "bridges", "data": []}

        scope = user_scope(user_id)
        matter_vecs = self.index.vectors_for_scope(scope)
        logic_vecs = self.index.logic_vectors_for_scope(scope)
        threads = self.source.threads(user_id)
        unit_of: dict[str, str] = {}
        summary_of: dict[str, str] = {}
        for tid, info in threads.items():
            summ = str(info.get("summary") or "")
            for mid in info.get("members") or ():
                if mid not in unit_of:
                    unit_of[mid] = tid
                    summary_of[mid] = summ

        def _sb_card(mid: str) -> dict:
            mem = self.core.canonical.get(mid)
            if mem is None:
                return {"id": mid, "source_refs": [], "own_spans": {}}
            attrs = dict(mem.attributes)
            refs = mem.provenance.source_refs
            ev_at = self._evidence_time(mem)
            ptr = self._pointers.get(mid) or {}
            if "own" in ptr:
                own_spans = {
                    r: (
                        None
                        if sp is None
                        else [list(x) if isinstance(x, tuple | list) else x for x in sp]
                    )
                    for r, sp in (ptr.get("own") or {}).items()
                }
            elif mid in self._spans:
                own_spans = {
                    r: [list(x) if isinstance(x, tuple | list) else x for x in sp]
                    for r, sp in self._spans[mid].items()
                }
            else:
                own_spans = {}
            source_refs = [
                {
                    "source_namespace": r.source_namespace,
                    "session_id": r.session_id,
                    "record_id": r.record_id,
                    "occurred_at": r.occurred_at.isoformat(),
                    **({"revision": r.revision} if r.revision is not None else {}),
                    **({"fingerprint": r.fingerprint} if r.fingerprint is not None else {}),
                }
                for r in refs
            ]
            return {
                "id": mid,
                "session_id": refs[0].session_id if refs else "",
                "created_at": ev_at.isoformat() if ev_at is not None else None,
                "holder": attrs.get("holder", ""),
                "stance": attrs.get("stance", ""),
                "matter": attrs.get("matter") or self._matter_text(mem),
                "logic": attrs.get("logic", ""),
                "content": mem.content,
                "stretch_id": unit_of.get(mid, ""),
                "stretch_summary": summary_of.get(mid, ""),
                "source_refs": source_refs,
                "own_spans": own_spans,
            }

        q_str = (query or "").strip()
        if not q_str:
            sb_order: dict[str, int] = {}
            for mid in logic_vecs:
                if mid not in matter_vecs:
                    continue
                mem = self.core.canonical.get(mid)
                if mem is not None:
                    seqs = self.source.seqs_of(r.record_id for r in mem.provenance.source_refs)
                    sb_order[mid] = min(seqs) if seqs else 0
            bridges = cross_domain_logic_pairs(
                matter_vecs,
                logic_vecs,
                unit_of=unit_of,
                sb_order=sb_order,
                min_logic_sim=float(min_logic_sim),
                max_matter_sim=float(max_matter_sim),
                top_k=top_k,
            )
            return {
                "mode": "bridges",
                "data": [
                    {
                        "logic_sim": round(b.logic_sim, 4),
                        "matter_sim": round(b.matter_sim, 4),
                        "separation_gain": round(b.separation_gain, 4),
                        "left": _sb_card(b.left_id),
                        "right": _sb_card(b.right_id),
                    }
                    for b in bridges
                ],
            }

        qv = np.asarray(self._embed_cached(q_str[:4096]), dtype=np.float32)
        qv /= max(float(np.linalg.norm(qv)), 1e-12)
        scored: list[tuple[float, float, str]] = []
        for mid, lv_raw in logic_vecs.items():
            lv = np.asarray(lv_raw, dtype=np.float32)
            lv /= max(float(np.linalg.norm(lv)), 1e-12)
            lsim = float(qv @ lv)
            if lsim < float(min_logic_sim):
                continue
            mv_raw = matter_vecs.get(mid)
            if mv_raw is not None:
                mv = np.asarray(mv_raw, dtype=np.float32)
                mv /= max(float(np.linalg.norm(mv)), 1e-12)
                msim = float(qv @ mv)
            else:
                msim = 0.0
            if msim > float(max_matter_sim):
                continue
            scored.append((lsim, msim, mid))
        scored.sort(key=lambda x: (-x[0], -(x[0] - x[1]), x[2]))
        return {
            "mode": "query",
            "query": q_str,
            "data": [
                {
                    "logic_sim": round(lsim, 4),
                    "matter_sim": round(msim, 4),
                    "separation_gain": round(lsim - msim, 4),
                    **_sb_card(mid),
                }
                for lsim, msim, mid in scored[:top_k]
            ],
        }

    def decision_hits(self, payload: dict) -> tuple[str, list, str]:
        """For the decision bypass: the question, its raw hits as messages (search order), and the
        person's language. Owner thread: reads the raw index and the source store."""
        from mr_mem_aml import line_read
        from mr_mem_aml.decision import Message

        # the same raw hits the readout gave (its search text, options included, and its raw_k),
        # so a note speaks of the evidence handed over, not of another search
        user_id, question = payload["user_id"].strip(), payload["query"].strip()
        if self.raw is None:
            return question, [], self.language_of(user_id)
        scope = user_scope(user_id)
        raw_as_of = payload.get("as_of")
        cutoff = None if raw_as_of is None else _parse_as_of(raw_as_of)
        cctx = self._cutoff_context(scope, user_id, cutoff) if cutoff is not None else None
        text = question
        options = payload.get("options")
        if self.config.append_options and options:
            text = text + "\n" + "\n".join(str(o) for o in options)
        q_text = text[:4096]
        req_profile = payload.get("profile")
        effective_policy_profile = payload.get("policy_profile") or self.config.policy_profile
        policy = self._read_policy(profile=req_profile)
        if effective_policy_profile == "production_assistant" and not policy.hard_forget_isolation:
            policy = replace(policy, hard_forget_isolation=True)
        limit = self.decision.hits if self.decision is not None else 30
        if self.config.raw_pieces or not policy.told_finds:
            sel = self._select_piece_hits(
                scope, user_id, q_text, policy, cutoff=cutoff, cctx=cctx
            )
            records = sel["given"][:limit]
            chars = sel["chars"]
            is_ai_rec = sel["is_ai_rec"]
            hits = []
            for r in records:
                m = self.source.message_by_record(r)
                if m is None:
                    continue
                content = (
                    line_read.cut_chars(m.content, chars[r])
                    if self.config.raw_pieces and is_ai_rec(r) and chars.get(r) is not None
                    else m.content
                )
                hits.append(
                    Message(
                        m.role,
                        content,
                        r,
                        m.occurred_at.isoformat() if self.source.time_given(r) else None,
                        speaker=m.speaker,
                    )
                )
            return question, hits, self.language_of(user_id)
        visible_records = None if cctx is None else cctx["visible_records"]
        _, sealed_records = self._sealed_targets(
            scope,
            user_id,
            q_text,
            cutoff=cutoff,
            cctx=cctx,
            hard_isolation=bool(
                policy.hard_forget_isolation
                or effective_policy_profile == "production_assistant"
            ),
        )
        records = [
            r
            for r in self._raw_records(
                user_id, q_text, policy, visible_records=visible_records
            )
            if (visible_records is None or r in visible_records) and r not in sealed_records
        ][:limit]
        hits = [
            Message(
                m.role,
                m.content,
                r,
                m.occurred_at.isoformat() if self.source.time_given(r) else None,
                speaker=m.speaker,
            )
            for r in records
            if (m := self.source.message_by_record(r)) is not None
        ]
        return question, hits, self.language_of(user_id)

    def _read_policy(self, *, profile: str | None = None):
        """line_read's policy; times on the person's clock (tz_minutes) unless it sets its own.
        When a single search request passes ``profile``, layer ``PROFILES[profile]`` on top of
        ``config.line_read`` so non-profile settings (e.g. ``logic_k``, ``logic_min_sim``,
        ``tz_minutes``) are preserved rather than wiped."""
        from mr_mem_aml.line_read import PROFILES, LineReadPolicy

        base_cfg = dict(self.config.line_read or {})
        if profile is not None:
            if profile not in PROFILES:
                raise ValueError("line_read profile must be 'aml', 'compact' or 'elastic'")
            base_cfg.pop("profile", None)
            return LineReadPolicy.of(
                {"tz_minutes": self.config.tz_minutes, **base_cfg, **PROFILES[profile]}
            )
        return LineReadPolicy.of({"tz_minutes": self.config.tz_minutes, **base_cfg})

    def _cutoff_context(self, scope, user_id: str, cutoff: datetime) -> dict:
        """Compute the six-layer historical visibility snapshot at knowledge cutoff ``cutoff``."""
        visible_records, max_seq = self.source.visible_records_at(user_id, cutoff)
        tree = self.tree_for(scope)
        mem_cache: dict[str, object] = {}

        def _get(mid: str):
            if mid not in mem_cache:
                mem_cache[mid] = self.core.canonical.get(mid)
            return mem_cache[mid]

        def _known_at_cutoff(mem) -> bool:
            if mem is None or mem.scope != scope or mem.known_at > cutoff:
                return False
            return all(ref.record_id in visible_records for ref in mem.provenance.source_refs)

        explicit_forgotten: list[tuple[str, str]] = []
        for f_mid, _, by_mid in tree.tense.forgotten_edges(cutoff=cutoff):
            if not _known_at_cutoff(_get(f_mid)):
                continue
            if by_mid and not _known_at_cutoff(_get(by_mid)):
                continue
            explicit_forgotten.append((f_mid, by_mid))
        forgotten_ids = {f_mid for f_mid, _ in explicit_forgotten}
        active_ids = self.core.canonical.active_ids_at(
            scope,
            cutoff,
            forgotten_at_cutoff=forgotten_ids,
            visible_records=visible_records,
        )
        for m in self.core.canonical.load_all():
            if m.scope != scope or m.memory_id in active_ids or m.memory_id in forgotten_ids:
                continue
            if m.lifecycle is MemoryLifecycle.ARCHIVED and _known_at_cutoff(m):
                explicit_forgotten.append((m.memory_id, ""))
                forgotten_ids.add(m.memory_id)
        return {
            "cutoff": cutoff,
            "visible_records": visible_records,
            "max_seq": max_seq,
            "active_ids": active_ids,
            "explicit_forgotten": tuple(explicit_forgotten),
            "forgotten_ids": forgotten_ids,
        }

    def _raw_records(
        self,
        user_id: str,
        text: str,
        policy,
        *,
        visible_records: set[str] | None = None,
    ) -> list[str]:
        """The raw search's messages in order (a message split into units counts once), as many
        as the readout takes: its head is the raw hits, the rest backs a fill."""
        hits = (
            self.raw.search(user_id, text, max(policy.raw_k, policy.raw_fill))
            if visible_records is None
            else self.raw.search(
                user_id,
                text,
                max(policy.raw_k, policy.raw_fill),
                allow=lambda u: u.record_id in visible_records,
            )
        )
        return list(dict.fromkeys(u.record_id for u, _ in hits))

    def _hyde_passage(self, text: str) -> str:
        """The hypothetical passage HyDE searches with ("" when it cannot be had: the question
        alone)."""
        from mr_mem.memory.providers.hybrid import PromptHyDEExpander

        if self._hyde is None:
            backend = (
                build_backend(self.config.hyde_backend, privacy=self.config.privacy)
                if self.config.hyde_backend
                else self.backend
            )
            self._hyde = PromptHyDEExpander(backend.complete) if backend is not None else False
        if not self._hyde:
            return ""
        try:
            return self._hyde.expand(text)
        except Exception as exc:  # noqa: BLE001 - HyDE is optional: the question alone still searches
            log.warning(
                "HyDE failed, searching with the question alone: %s",
                sanitize_log_text(exc, limit=200),
            )
            return ""

    def _fuse(
        self,
        user_id: str,
        text: str,
        share: float,
        *,
        visible_records: set[str] | None = None,
        active_at_cutoff: set[str] | None = None,
    ):
        """The two routes on the SBs (design 5.5): each SB by the best vector score of its
        messages and by its first line's, each over the question's best, averaged; the SBs at
        least ``share`` of the best, best first. The raw hits: messages at that share of the best
        on the raw route that are under them or not compiled, with the parts hit."""
        import numpy as np

        units = self.raw.near(user_id, text, 0.0)
        if visible_records is not None:
            units = [(u, s) for u, s in units if u.record_id in visible_records]
        if not units:
            return [], [], {}
        top = units[0][1] or 1.0
        best: dict[str, float] = {}
        # the part of a message the question hit is its own best part (units come best first):
        # on a one-topic history every part clears the share, so the share cannot pick it (11-09)
        parts: dict[str, set[int] | None] = {}
        for u, s in units:
            rel = s / top
            if u.record_id not in best:
                best[u.record_id] = rel
                parts[u.record_id] = set(u.paras) if u.paras else None
        q = np.array(self._embed_cached(text))
        q /= np.linalg.norm(q) or 1.0
        blocks = {
            b
            for r in best
            for b in self._blocks_by_record.get(r, ())
            if (active_at_cutoff is None or b in active_at_cutoff)
            and self.core.canonical.get(b) is not None
        }

        def refs(b: str) -> list[str]:
            return [x.record_id for x in self.core.canonical.get(b).provenance.source_refs]

        line_of: dict[str, float] = {}
        for b in blocks:
            mem = self.core.canonical.get(b)
            first = (
                self._matter_text(mem)
                if dict(mem.attributes).get("matter")
                else mem.content.split(chr(10))[0]
            )
            v = np.array(self._embed_cached(first))
            line_of[b] = float(q @ v) / (float(np.linalg.norm(v)) or 1.0)
        if not line_of:
            return [], [r for r in best if best[r] >= share], parts
        top_line = max(line_of.values()) or 1.0
        score = {
            b: (max((best.get(r, 0.0) for r in refs(b)), default=0.0) + line_of[b] / top_line) / 2
            for b in blocks
        }
        top_f = max(score.values()) or 1.0
        chosen = sorted((b for b in blocks if score[b] >= share * top_f), key=lambda b: -score[b])
        under = {r for b in chosen for r in refs(b)}
        records = [
            r
            for r in sorted(best, key=lambda r: -best[r])
            if best[r] >= share and (r in under or not self._blocks_by_record.get(r))
        ]
        return chosen, records, {r: parts.get(r) for r in records}

    def _read_fns(
        self,
        scope,
        user_id: str,
        text: str,
        *,
        cutoff: datetime | None = None,
        cctx: dict | None = None,
    ) -> dict:
        """What line_read.compose asks of this history: the Line, the SBs and the words, by id.
        Owner thread. Apart from _line_read so that a reader over several compiled histories
        can answer each id from the history that holds it."""
        from mr_mem_aml import line_read

        if cutoff is not None and cctx is None:
            cctx = self._cutoff_context(scope, user_id, cutoff)
        visible_records: set[str] | None = None if cctx is None else cctx["visible_records"]
        max_seq: int | None = None if cctx is None else cctx["max_seq"]
        active_at_cutoff: set[str] | None = None if cctx is None else cctx["active_ids"]

        tree = self.tree_for(scope)
        # now: the person's latest message, so a replayed or offline history reads as it stood then
        lines, far = tree.lines, datetime(9999, 1, 1, tzinfo=UTC)
        edge_cutoff = cutoff if cutoff is not None else far
        now = (
            cutoff
            if cutoff is not None
            else (self.source.last_time(user_id) or self._clock.now())
        )

        def nodes(block: str):
            return lines.nodes_for_state(block)

        def parents(block: str, kind: str | None = None) -> list[str]:
            if active_at_cutoff is None:
                return list(
                    dict.fromkeys(
                        lines.get_node(p).block_id
                        for n in nodes(block)
                        for p in lines.parents_at(n.node_id, edge_cutoff, kind=kind)
                    )
                )
            return list(
                dict.fromkeys(
                    bid
                    for n in nodes(block)
                    for p in lines.parents_at(n.node_id, edge_cutoff, kind=kind)
                    if (bid := lines.get_node(p).block_id) in active_at_cutoff
                )
            )

        def children(block: str, kind: str | None = None) -> list[str]:
            if active_at_cutoff is None:
                return list(
                    dict.fromkeys(
                        lines.get_node(c).block_id
                        for n in nodes(block)
                        for c in lines.children_at(n.node_id, edge_cutoff, kind=kind)
                    )
                )
            return list(
                dict.fromkeys(
                    bid
                    for n in nodes(block)
                    for c in lines.children_at(n.node_id, edge_cutoff, kind=kind)
                    if (bid := lines.get_node(c).block_id) in active_at_cutoff
                )
            )

        steps: dict[str, line_read.Step] = {}
        raw_places = self.source.places(user_id)
        raw_session_at = self.source.session_times(user_id)
        if visible_records is None:
            places = raw_places
            session_at = raw_session_at
        else:
            places = {r: pos for r, pos in raw_places.items() if r in visible_records}
            session_at = {r: t for r, t in raw_session_at.items() if r in visible_records}
        user_gen = self._user_generation.get(user_id, 0)
        gen_key = (user_id, user_gen)
        if cutoff is None:
            mem_store = self.__dict__.setdefault("_mem_gen_cache", {})
            mem_map = mem_store.get(gen_key)
            if mem_map is None:
                for old_k in [k for k in mem_store if k[0] == user_id]:
                    mem_store.pop(old_k, None)
                if len(mem_store) >= 64:
                    mem_store.pop(next(iter(mem_store)), None)
                mem_map = {}
                mem_store[gen_key] = mem_map
        else:
            mem_map = {}

        def _get_mem(mid: str):
            if mid not in mem_map:
                mem_map[mid] = self.core.canonical.get(mid)
            return mem_map[mid]

        if cutoff is None:
            msg_store = self.__dict__.setdefault("_msg_gen_cache", {})
            msg_key = (user_id, user_gen, len(places))
            msg_map = msg_store.get(msg_key)
            if msg_map is None:
                for old_k in [k for k in msg_store if k[0] == user_id]:
                    msg_store.pop(old_k, None)
                if len(msg_store) >= 64:
                    msg_store.pop(next(iter(msg_store)), None)
                msg_map = {}
                msg_store[msg_key] = msg_map
        else:
            msg_map = {}

        def _get_msg(record: str):
            if record not in msg_map:
                msg_map[record] = (
                    self.source.message_by_record(record),
                    self.source.time_given(record),
                )
            return msg_map[record]

        @cache
        def direct_settlers(block: str) -> tuple[str, ...]:
            if active_at_cutoff is None:
                return tuple(
                    b for b in tree.tense.settled_by(block, now)
                    if b != block and (m := _get_mem(b)) is not None
                    and m.scope == scope and m.lifecycle is MemoryLifecycle.ACTIVE and m.content
                )
            return tuple(
                b for b in tree.tense.settled_by(block, now)
                if b != block and b in active_at_cutoff
                and (m := _get_mem(b)) is not None
                and m.scope == scope and m.content
            )

        def step(block: str) -> line_read.Step:
            if block not in steps:
                memory = _get_mem(block)
                given = (
                    []
                    if memory is None
                    else [
                        r.occurred_at
                        for r in memory.provenance.source_refs
                        if _get_msg(r.record_id)[1]
                    ]
                )
                at = (
                    []
                    if memory is None
                    else [
                        places[r.record_id]
                        for r in memory.provenance.source_refs
                        if r.record_id in places
                    ]
                )
                on = nodes(block)
                later = []
                for by in direct_settlers(block):
                    m = _get_mem(by)
                    got = (
                        []
                        if m is None
                        else [
                            places[r.record_id]
                            for r in m.provenance.source_refs
                            if r.record_id in places
                        ]
                    )
                    if got and min(got) not in later:
                        later.append(min(got))
                attrs = {} if memory is None else dict(memory.attributes)
                is_confirmed = (
                    bool(on) and bool(tree.confirmed(on[0].node_id, now))
                    if active_at_cutoff is None
                    else bool(on)
                    and (bool(tree.tense.said_happened(block)) or bool(direct_settlers(block)))
                )
                steps[block] = line_read.Step(
                    "" if memory is None else memory.content,
                    min(given) if given else None,
                    is_confirmed,
                    min(at) if at else None,
                    tuple(later),
                    None
                    if memory is None or given
                    else min(
                        (
                            session_at[r.record_id]
                            for r in memory.provenance.source_refs
                            if r.record_id in session_at
                        ),
                        default=None,
                    ),
                    holder=str(attrs.get("holder") or ""),
                    stance=str(attrs.get("stance") or ""),
                )
            return steps[block]

        @cache
        def successors(block: str) -> list[str]:
            """Keep direct settlements and terminal updates within four explicit edges."""
            frontier = set(direct_settlers(block))
            keep = frontier.copy()
            visited = {block, *frontier}
            for _ in range(3):
                following = set()
                for b in frontier:
                    kids = direct_settlers(b)
                    if kids:
                        following.update(kids)
                    else:
                        keep.add(b)
                frontier = following - visited
                if not frontier:
                    break
                visited.update(frontier)
            keep.update(frontier)
            return sorted(keep, key=lambda b: (*line_read._order(step(b)), b))

        def sources(block: str) -> list[str]:
            memory = _get_mem(block)
            if memory is None:
                return []
            if visible_records is None:
                return [r.record_id for r in memory.provenance.source_refs]
            return [
                r.record_id
                for r in memory.provenance.source_refs
                if r.record_id in visible_records
            ]

        def message(record: str):
            if visible_records is not None and record not in visible_records:
                return None
            m, _tg = _get_msg(record)
            return (
                None
                if m is None
                else line_read.RawMessage(
                    m.content,
                    m.role,
                    m.occurred_at if m.time_given else None,
                    places.get(record),
                    None if m.time_given else session_at.get(record),
                    speaker=m.speaker,
                )
            )

        if active_at_cutoff is None:
            standing = [
                b
                for b in self._standing.get(scope, ())
                if (m := _get_mem(b)) is not None
                and m.lifecycle is MemoryLifecycle.ACTIVE
            ]
        else:
            standing = [
                b for b in self._standing.get(scope, ()) if b in active_at_cutoff
            ]
        question: list = []
        tok_cache: dict[str, set[str]] = {}

        def _scope_vecs() -> dict:
            sv_store = self.__dict__.setdefault("_scope_vecs_cache", {})
            vecs = sv_store.get(gen_key)
            if vecs is None:
                for old_k in [k for k in sv_store if k[0] == user_id]:
                    sv_store.pop(old_k, None)
                if len(sv_store) >= 64:
                    sv_store.pop(next(iter(sv_store)), None)
                vecs = self.index.vectors_for_scope(scope) if self.index is not None else {}
                sv_store[gen_key] = vecs
            return vecs

        def relevance(block: str) -> float:  # how close the step's matter is to the question
            import numpy as np

            memory = _get_mem(block)
            if memory is None or self.embedding is None:
                return 0.0
            if not question:
                question.append(np.array(self._embed_cached(text)))
            q, v = question[0], np.array(self._embed_cached(self._matter_text(memory)))
            return float(q @ v) / (np.linalg.norm(q) * np.linalg.norm(v) or 1)

        def similarity(left: str, right: str) -> float:
            if left == right:
                return 1.0
            vecs = _scope_vecs()
            vl = vecs.get(left)
            vr = vecs.get(right)
            if vl is None and (ml := _get_mem(left)) is not None:
                vl = self._vectors.get(self._matter_text(ml))
            if vr is None and (mr := _get_mem(right)) is not None:
                vr = self._vectors.get(self._matter_text(mr))
            if vl is not None and vr is not None:
                import numpy as np

                al, ar = np.asarray(vl, dtype=np.float32), np.asarray(vr, dtype=np.float32)
                denom = float(np.linalg.norm(al) * np.linalg.norm(ar))
                return float(al @ ar) / denom if denom > 0.0 else 0.0
            for x in (left, right):
                if x not in tok_cache:
                    st_txt = step(x).text.split("\n")[0]
                    tok_cache[x] = {
                        t
                        for t in lexical_tokens(line_read.STAMP.sub("", st_txt))
                        if len(t) > 1 and t not in line_read._QUERY_STOPWORDS
                    }
            tl, tr = tok_cache[left], tok_cache[right]
            if len(tl) < 4 or len(tr) < 4:
                return 0.0
            return len(tl & tr) / ((len(tl) * len(tr)) ** 0.5)

        all_blocks = list(
            dict.fromkeys(
                b
                for r in places
                for b in self._blocks_by_record.get(r, ())
                if active_at_cutoff is None or b in active_at_cutoff
            )
        )
        # Bidirectional conflict map over ACTIVE memories in this scope (contradicts_memory_ids)
        # and explicit archived/forgotten pairs (from TenseStore.forgotten & ARCHIVED lifecycle).
        if cutoff is None:
            conflict_store = self.__dict__.setdefault("_conflict_gen_cache", {})
            cached_cg = conflict_store.get(gen_key)
            if cached_cg is None:
                for old_k in [k for k in conflict_store if k[0] == user_id]:
                    conflict_store.pop(old_k, None)
                if len(conflict_store) >= 64:
                    conflict_store.pop(next(iter(conflict_store)), None)
                cmap: dict[str, list[str]] = {}
                archived_ids: list[str] = []
                for m in self.core.canonical.load_all():
                    if m.scope != scope:
                        continue
                    if m.lifecycle is MemoryLifecycle.ARCHIVED:
                        archived_ids.append(m.memory_id)
                        continue
                    if m.lifecycle is not MemoryLifecycle.ACTIVE:
                        continue
                    for cid in m.contradicts_memory_ids:
                        if cid == m.memory_id:
                            continue
                        cm = _get_mem(cid)
                        if (
                            cm is not None
                            and cm.scope == scope
                            and cm.lifecycle is MemoryLifecycle.ACTIVE
                        ):
                            lst_a = cmap.setdefault(m.memory_id, [])
                            if cid not in lst_a:
                                lst_a.append(cid)
                            lst_b = cmap.setdefault(cid, [])
                            if m.memory_id not in lst_b:
                                lst_b.append(m.memory_id)
                tense_pairs = [(f_mid, by_mid) for f_mid, _, by_mid in tree.tense.forgotten_edges()]
                tense_targets = {f_mid for f_mid, _ in tense_pairs}
                for aid in archived_ids:
                    if aid not in tense_targets:
                        tense_pairs.append((aid, ""))
                cached_cg = (cmap, tuple(tense_pairs))
                conflict_store[gen_key] = cached_cg
            conflict_map, explicit_forgotten = cached_cg
        else:
            cmap = {}
            assert active_at_cutoff is not None and cctx is not None
            for m in self.core.canonical.load_all():
                if m.scope != scope or m.memory_id not in active_at_cutoff:
                    continue
                for cid in m.contradicts_memory_ids:
                    if cid == m.memory_id or cid not in active_at_cutoff:
                        continue
                    cm = _get_mem(cid)
                    if cm is not None and cm.scope == scope:
                        lst_a = cmap.setdefault(m.memory_id, [])
                        if cid not in lst_a:
                            lst_a.append(cid)
                        lst_b = cmap.setdefault(cid, [])
                        if m.memory_id not in lst_b:
                            lst_b.append(m.memory_id)
            conflict_map = cmap
            explicit_forgotten = cctx["explicit_forgotten"]

        def conflicts(block: str) -> list[str]:
            return list(conflict_map.get(block, ()))

        def matter_text(block: str) -> str:
            m = _get_mem(block)
            return "" if m is None else self._matter_text(m)

        return {
            "step": step, "sources": sources, "parents": parents, "children": children,
            "message": message, "standing": standing, "relevance": relevance,
            "span": lambda block, record: self._spans.get(block, {}).get(record),
            "pointers": self._pointers.get,
            "threads": (
                (lambda: self.source.threads(user_id))
                if cutoff is None
                else (
                    lambda: self.source.threads(
                        user_id, max_seq=max_seq, allowed_members=active_at_cutoff
                    )
                )
            ),
            "blocks_of": (
                (lambda r: self._blocks_by_record.get(r, ()))
                if active_at_cutoff is None
                else (
                    lambda r: tuple(
                        b
                        for b in self._blocks_by_record.get(r, ())
                        if b in active_at_cutoff
                    )
                    if r in visible_records
                    else ()
                )
            ),
            "successors": successors,
            "conflicts": conflicts,
            "pasted": self._pasted,
            "similarity": similarity,
            "all_blocks": all_blocks,
            "explicit_forgotten": explicit_forgotten,
            "matter_text": matter_text,
            "embed_text": self._embed_cached if self.embedding is not None else None,
            "all_records": list(places),
        }

    def _select_piece_hits(
        self,
        scope,
        user_id: str,
        text: str,
        policy,
        *,
        cutoff: datetime | None = None,
        cctx: dict | None = None,
    ) -> dict:
        """Shared upward/subordinate evidence selection for piece readout and decision_hits."""
        import collections

        from mr_mem.memory.retrieval import MemoryRetrievalQuery
        from mr_mem_aml import line_read

        if cutoff is not None and cctx is None:
            cctx = self._cutoff_context(scope, user_id, cutoff)
        visible_records: set[str] | None = None if cctx is None else cctx["visible_records"]
        max_seq: int | None = None if cctx is None else cctx["max_seq"]
        active_at_cutoff: set[str] | None = None if cctx is None else cctx["active_ids"]

        user_gen = self._user_generation.get(user_id, 0)
        compiled_ranges = self.source.compiled_seq_ranges(user_id)
        if max_seq is not None:
            compiled_ranges = tuple(
                (lo, min(hi, max_seq)) for lo, hi in compiled_ranges if lo <= max_seq
            )
        raw_meta = self.source.record_meta(user_id)
        meta = (
            raw_meta
            if visible_records is None
            else {r: v for r, v in raw_meta.items() if r in visible_records}
        )
        gen_key = (user_id, user_gen)
        meta_key = (user_id, user_gen, len(meta))

        if cutoff is None:
            mem_store = self.__dict__.setdefault("_mem_gen_cache", {})
            mem_map = mem_store.get(gen_key)
            if mem_map is None:
                for old_k in [k for k in mem_store if k[0] == user_id]:
                    mem_store.pop(old_k, None)
                if len(mem_store) >= 64:
                    mem_store.pop(next(iter(mem_store)), None)
                mem_map = {}
                mem_store[gen_key] = mem_map
        else:
            mem_map = {}

        def _get_mem(mid: str):
            if mid not in mem_map:
                mem_map[mid] = self.core.canonical.get(mid)
            return mem_map[mid]

        if cutoff is None:
            owners_store = self.__dict__.setdefault("_owners_gen_cache", {})
            owners_map = owners_store.get(meta_key)
            if owners_map is None:
                for old_k in [k for k in owners_store if k[0] == user_id]:
                    owners_store.pop(old_k, None)
                if len(owners_store) >= 64:
                    owners_store.pop(next(iter(owners_store)), None)
                owners_map = {}
                owners_store[meta_key] = owners_map
        else:
            owners_map = {}

        def _owners_fast(unit) -> tuple[str, ...]:
            uid = unit.unit_id
            got = owners_map.get(uid)
            if got is None:
                blocks = (
                    unit.blocks
                    if uid.startswith("piece:")
                    else self._whole_owners.get(unit.record_id, ())
                )
                if active_at_cutoff is None:
                    got = tuple(
                        b
                        for b in blocks
                        if (m := _get_mem(b)) is not None and m.lifecycle is MemoryLifecycle.ACTIVE
                    )
                else:
                    got = tuple(b for b in blocks if b in active_at_cutoff)
                owners_map[uid] = got
            return got

        records: list[str] = []
        owners: dict[str, list[str]] = {}
        chars: dict[str, list | None] = {}
        sealed_blocks: frozenset[str] = frozenset()
        sealed_records: frozenset[str] = frozenset()

        def _record_unit(unit) -> None:
            r = unit.record_id
            if r in sealed_records:
                return
            u_bs = _owners_fast(unit)
            if sealed_blocks and u_bs and all(b in sealed_blocks for b in u_bs):
                return
            if r not in owners:
                records.append(r)
                owners[r], chars[r] = [], []
            for b in u_bs:
                if b not in sealed_blocks and b not in owners[r]:
                    owners[r].append(b)
            if chars[r] is not None:
                chars[r] = None if unit.spans is None else chars[r] + list(unit.spans)

        # the hits are pieces: raw_k counts them, a message's other pieces are not brought along.
        # told_finds off: the assistant's words are down-weighted — they never compete with the
        # person's own words inside the upward finder pool, and find no SB on their own; at most
        # top-ranked assistant pieces inside raw_k (<= 2 per reply) hang under an SB already found.
        def _is_ai_rec(r: str) -> bool:
            info = meta.get(r)
            if info is not None:
                return info[0] == "assistant" and not info[1]
            m = self.source.message_by_record(r)
            return m is not None and m.role == "assistant" and not m.speaker

        def _is_compiled_ai_filler(r: str) -> bool:
            if not _is_ai_rec(r) or not compiled_ranges:
                return False
            info = meta.get(r)
            seq = info[2] if info is not None else (self.source.seqs_of([r]) or [0])[0]
            return any(lo <= seq <= hi for lo, hi in compiled_ranges)

        def _is_human_sb(b: str) -> bool:
            mem = _get_mem(b)
            if mem is None:
                return False
            return any(
                not _is_ai_rec(sr.record_id)
                and (meta.get(sr.record_id) or ("user",))[0] != "system"
                for sr in mem.provenance.source_refs
            )

        hu_chars_cache: dict[str, int] = {}
        hs_cache: dict[str, tuple[str, str]] = {}

        def _sb_holder_stance(b: str) -> tuple[str, str]:
            if b not in hs_cache:
                mem = _get_mem(b)
                if mem is None:
                    hs_cache[b] = ("", "")
                else:
                    attrs = dict(mem.attributes)
                    hs_cache[b] = (
                        str(attrs.get("holder") or ""),
                        str(attrs.get("stance") or ""),
                    )
            return hs_cache[b]

        def _sb_allows_ai_raw(b: str) -> bool:
            holder, stance = _sb_holder_stance(b)
            if holder in ("assistant", "other") or stance == "hypothetical":
                return False
            if b not in hu_chars_cache:
                mem = _get_mem(b)
                if mem is None:
                    hu_chars_cache[b] = 0
                else:
                    tot = 0
                    for sr in mem.provenance.source_refs:
                        if not _is_ai_rec(sr.record_id):
                            m = self.source.message_by_record(sr.record_id)
                            if m is not None:
                                p_spans = self._pasted(sr.record_id)
                                p_len = 0
                                if p_spans:
                                    cur_s, cur_e = -1, -1
                                    for a, z in sorted(tuple(x) for x in p_spans):
                                        if a <= cur_e:
                                            cur_e = max(cur_e, z)
                                        else:
                                            if cur_e > cur_s:
                                                p_len += cur_e - cur_s
                                            cur_s, cur_e = a, z
                                    if cur_e > cur_s:
                                        p_len += cur_e - cur_s
                                own_len = max(0, len(m.content) - p_len)
                                if own_len == 0 and m.content:
                                    own_len = 1
                                tot += own_len
                    hu_chars_cache[b] = tot
            return 0 < hu_chars_cache[b] <= 4000

        fns = self._read_fns(scope, user_id, text, cutoff=cutoff, cctx=cctx)
        if (policy.forget_scope or policy.hard_forget_isolation) and (
            fns["standing"] or fns["explicit_forgotten"] or fns["all_blocks"]
        ):
            if cutoff is None:
                forget_store = self.__dict__.setdefault("_forget_gen_cache", {})
                f_key = (
                    user_id,
                    user_gen,
                    len(meta),
                    bool(self.embedding is not None),
                    bool(policy.hard_forget_isolation),
                )
                cached_seal = forget_store.get(f_key)
                if cached_seal is None:
                    sb_s, rec_s = line_read.forgotten_targets(
                        fns["standing"],
                        fns["all_blocks"],
                        list(meta),
                        step=fns["step"],
                        sources=fns["sources"],
                        pointers=fns["pointers"],
                        message=fns["message"],
                        blocks_of=fns["blocks_of"],
                        similarity=fns["similarity"] if self.embedding is not None else None,
                        explicit_forgotten=fns["explicit_forgotten"],
                        hard_isolation=policy.hard_forget_isolation,
                        embed_text=fns["embed_text"],
                        matter_text=fns["matter_text"],
                        all_records=list(meta),
                        parents=fns["parents"],
                        threads=fns["threads"],
                    )
                    for old_k in [k for k in forget_store if k[0] == user_id]:
                        forget_store.pop(old_k, None)
                    if len(forget_store) >= 64:
                        forget_store.pop(next(iter(forget_store)), None)
                    cached_seal = (frozenset(sb_s), frozenset(rec_s))
                    forget_store[f_key] = cached_seal
                sealed_blocks, sealed_records = cached_seal
            else:
                sb_s, rec_s = line_read.forgotten_targets(
                    fns["standing"],
                    fns["all_blocks"],
                    list(meta),
                    step=fns["step"],
                    sources=fns["sources"],
                    pointers=fns["pointers"],
                    message=fns["message"],
                    blocks_of=fns["blocks_of"],
                    similarity=fns["similarity"] if self.embedding is not None else None,
                    explicit_forgotten=fns["explicit_forgotten"],
                    hard_isolation=policy.hard_forget_isolation,
                    embed_text=fns["embed_text"],
                    matter_text=fns["matter_text"],
                    all_records=list(meta),
                    parents=fns["parents"],
                    threads=fns["threads"],
                )
                sealed_blocks, sealed_records = frozenset(sb_s), frozenset(rec_s)

        unadopt_q_cache: dict[str, bool] = {}
        person_tok_cache: dict[str, set[str]] = {}
        asks_assistant = line_read.query_asks_assistant(text)
        asks_user_adoption = line_read.query_asks_user_adoption(text)
        q_subst = line_read.substantive_query_tokens(text, stem_only=False)

        def _person_tokens(b: str) -> set[str]:
            if b in person_tok_cache:
                return person_tok_cache[b]
            toks: set[str] = set()
            mem = _get_mem(b)
            if mem is not None:
                first = line_read.STAMP.sub("", mem.content.split("\n")[0])
                person_clause = first.split("; the assistant")[0].split("，助手")[0]
                toks |= line_read.substantive_query_tokens(person_clause, stem_only=False)
                for sr in mem.provenance.source_refs:
                    if not _is_ai_rec(sr.record_id):
                        m = self.source.message_by_record(sr.record_id)
                        if m is not None:
                            toks |= line_read.substantive_query_tokens(m.content, stem_only=False)
            person_tok_cache[b] = toks
            return toks

        def _is_unadopted_question_sb(b: str) -> bool:
            if b in unadopt_q_cache:
                return unadopt_q_cache[b]
            holder, stance = _sb_holder_stance(b)
            if holder != "self" or stance != "question":
                unadopt_q_cache[b] = False
                return False
            mem = _get_mem(b)
            if mem is not None:
                ai_seqs: list[int] = []
                hu_seqs: list[int] = []
                for sr in mem.provenance.source_refs:
                    rid = sr.record_id
                    info = meta.get(rid)
                    seq = info[2] if info is not None else (self.source.seqs_of([rid]) or [0])[0]
                    if _is_ai_rec(rid):
                        ai_seqs.append(seq)
                    elif (info or ("user",))[0] != "system":
                        hu_seqs.append(seq)
                if ai_seqs and hu_seqs and max(hu_seqs) > min(ai_seqs):
                    unadopt_q_cache[b] = False
                    return False
            follow = set(fns["successors"](b))
            c1 = list(fns["children"](b))
            follow.update(c1)
            for mid in c1:
                follow.update(fns["children"](mid))
            for fb in follow:
                if fb == b or not _is_human_sb(fb):
                    continue
                fh, fs = _sb_holder_stance(fb)
                if fh not in ("assistant", "other") and fs != "hypothetical":
                    unadopt_q_cache[b] = False
                    return False
            unadopt_q_cache[b] = True
            return True

        # Adoption-only assistant guard: ordinary queries keep ai_per_sb = 2 intact;
        # unadopted-question tightening activates strictly on user-adoption commitment traps.
        def _is_tight_q(b: str) -> bool:
            return (
                policy.tight_question_ai
                and asks_user_adoption
                and not asks_assistant
                and _is_unadopted_question_sb(b)
            )

        def _tight_can_self_anchor(b: str) -> bool:
            if not _is_tight_q(b):
                return True
            return bool(q_subst & _person_tokens(b))

        finders: list[str] = []
        ai_finders: list[str] = []
        ai_priority_records: list[str] = []
        ai_priority_joint: list[str] = []
        ai_rare_records: list[str] = []
        ai_rare_bs: list[str] = []
        rare_owners: dict[str, list[str]] = {}
        ai_top_joint: list[str] = []
        ai_per_rec: dict[str, int] = {}
        ai_per_sb: dict[str, int] = {}
        orphan_ai_host: dict[str, tuple[str, ...]] = {}
        mixed_units: list = []
        pre_seal_raw_rank: dict[str, int] = {}
        pre_seal_sb_rank: dict[str, int] = {}
        if policy.told_finds:
            raw_told = (
                self.raw.search(user_id, text, min(policy.raw_k, 100))
                if visible_records is None
                else self.raw.search(
                    user_id,
                    text,
                    min(policy.raw_k, 100),
                    allow=lambda u: u.record_id in visible_records,
                )
            )
            for idx_u, (unit, _) in enumerate(raw_told):
                if unit.record_id not in pre_seal_raw_rank:
                    pre_seal_raw_rank[unit.record_id] = idx_u
                _record_unit(unit)
        else:
            def _is_finder_unit(unit) -> bool:
                r = unit.record_id
                if visible_records is not None and r not in visible_records:
                    return False
                if r in sealed_records:
                    return False
                u_bs = _owners_fast(unit)
                if sealed_blocks and u_bs and all(b in sealed_blocks for b in u_bs):
                    return False
                if not _is_ai_rec(r):
                    return True
                if u_bs:
                    return False
                return not _is_compiled_ai_filler(r)

            finder_units = self.raw.search(
                user_id, text, min(max(policy.raw_k * 2, 20), 100), allow=_is_finder_unit
            )
            for unit, _ in finder_units[: policy.raw_k]:
                _record_unit(unit)
                if unit.record_id in owners and unit.record_id not in finders:
                    finders.append(unit.record_id)
            q_specific = {
                t
                for t in lexical_tokens(text)
                if len(t) >= 2 and t not in line_read._QUERY_STOPWORDS
            }
            human_top_terms = {
                t for u, _ in finder_units[:5] for t in lexical_tokens(u.text)
            }
            mixed_units = (
                self.raw.search(user_id, text, min(max(policy.raw_k * 2, 20), 100))
                if visible_records is None
                else self.raw.search(
                    user_id,
                    text,
                    min(max(policy.raw_k * 2, 20), 100),
                    allow=lambda u: u.record_id in visible_records,
                )
            )
            for m_idx, (unit, _) in enumerate(mixed_units):
                if unit.record_id not in pre_seal_raw_rank:
                    pre_seal_raw_rank[unit.record_id] = m_idx
                r = unit.record_id
                if r in sealed_records:
                    continue
                u_owners = [b for b in _owners_fast(unit) if b not in sealed_blocks]
                if not (_is_ai_rec(r) and u_owners):
                    continue
                joint_bs = [b for b in u_owners if _is_human_sb(b) and _sb_allows_ai_raw(b)]
                elig_bs = [
                    b for b in joint_bs if not _is_tight_q(b) and ai_per_sb.get(b, 0) < 2
                ]
                if not elig_bs or ai_per_rec.get(r, 0) >= 2:
                    continue
                ai_per_rec[r] = ai_per_rec.get(r, 0) + 1
                for b in elig_bs:
                    ai_per_sb[b] = ai_per_sb.get(b, 0) + 1
                _record_unit(unit)
                anchor_bs = [jb for jb in elig_bs if _tight_can_self_anchor(jb)]
                is_priority = m_idx < 3 and (
                    m_idx == 0
                    or bool((q_specific & set(lexical_tokens(unit.text))) - human_top_terms)
                )
                if is_priority and anchor_bs:
                    if r not in ai_priority_records:
                        ai_priority_records.append(r)
                    for jb in anchor_bs:
                        if jb not in ai_priority_joint:
                            ai_priority_joint.append(jb)
                else:
                    if m_idx < policy.raw_k and anchor_bs and r not in ai_finders:
                        ai_finders.append(r)
                    if m_idx < 3:
                        for jb in anchor_bs:
                            if jb not in ai_top_joint:
                                ai_top_joint.append(jb)
            if policy.ai_rare_finds and mixed_units:
                import re

                special_q = {
                    tok.strip().casefold()
                    for tok in (
                        *re.findall(r"\d+(?:[.,:/-]\d+)*[%‰℃°]?", text),
                        *re.findall(
                            r"[「『\"'“‘`]\s*([^「『\"'”’`]{1,24}?)\s*[」』\"'”’`]", text
                        ),
                        *(
                            w
                            for w in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{1,}", text)
                            if w.casefold() not in line_read._QUERY_STOPWORDS
                        ),
                    )
                    if tok.strip()
                    and (len(tok.strip()) >= 2 or any(ch in tok for ch in "%‰℃°"))
                }
                lexical_q = {
                    t
                    for t in lexical_tokens(text)
                    if len(t) >= 2 and t not in line_read._QUERY_STOPWORDS
                }
                human_low = "\n".join(u.text for u, _ in finder_units[: policy.raw_k]).casefold()
                human_toks = {
                    t for u, _ in finder_units[: policy.raw_k] for t in lexical_tokens(u.text)
                }
                miss_special = {t for t in special_q if t not in human_low}
                miss_lexical = {t for t in lexical_q if t not in human_toks}
                if miss_special or miss_lexical:
                    rare_per_rec: dict[str, int] = {}
                    rare_per_sb: dict[str, int] = {}
                    for unit, _ in mixed_units[:10]:
                        r = unit.record_id
                        if r in sealed_records:
                            continue
                        u_owners = [b for b in _owners_fast(unit) if b not in sealed_blocks]
                        if not (_is_ai_rec(r) and u_owners):
                            continue
                        elig_rare = [
                            b
                            for b in u_owners
                            if _sb_holder_stance(b)[0] != "other"
                            and _sb_holder_stance(b)[1] != "hypothetical"
                            and not _is_tight_q(b)
                            and rare_per_sb.get(b, 0) < 2
                        ]
                        if not elig_rare or rare_per_rec.get(r, 0) >= 2:
                            continue
                        u_low = unit.text.casefold()
                        hit_rare = any(t in u_low for t in miss_special) or (
                            bool(miss_lexical)
                            and bool(miss_lexical & set(lexical_tokens(unit.text)))
                        )
                        if not hit_rare:
                            continue
                        rare_per_rec[r] = rare_per_rec.get(r, 0) + 1
                        for b in elig_rare:
                            rare_per_sb[b] = rare_per_sb.get(b, 0) + 1
                            if b not in ai_rare_bs:
                                ai_rare_bs.append(b)
                            if b not in ai_top_joint:
                                ai_top_joint.append(b)
                        _record_unit(unit)
                        if r in owners and r not in ai_rare_records:
                            ai_rare_records.append(r)
                        rare_owners[r] = list(
                            dict.fromkeys([*rare_owners.get(r, []), *elig_rare])
                        )
        def _is_active_sb(mid: str) -> bool:
            if mid in sealed_blocks:
                return False
            if active_at_cutoff is not None:
                return mid in active_at_cutoff
            m = _get_mem(mid)
            return m is not None and m.lifecycle is MemoryLifecycle.ACTIVE

        sb_search = None if self.index is None else self.index.retrieval()
        sb_cand_limit = 100 if cutoff is not None else min(policy.sb_k, 100)
        raw_sb_cands = (
            []
            if sb_search is None
            else sb_search.search(
                MemoryRetrievalQuery(scope=scope, text=text, limit=sb_cand_limit)
            )
        )
        for s_idx, c in enumerate(raw_sb_cands):
            if active_at_cutoff is not None and (
                c.memory_id not in active_at_cutoff and c.memory_id not in sealed_blocks
            ):
                continue
            if c.memory_id not in pre_seal_sb_rank:
                pre_seal_sb_rank[c.memory_id] = s_idx
        sb_hits = [c.memory_id for c in raw_sb_cands if _is_active_sb(c.memory_id)]
        if cutoff is not None:
            sb_hits = sb_hits[: min(policy.sb_k, 100)]
        logic_cand_limit = 100 if cutoff is not None else min(policy.logic_k, 100)
        logic_hits = (
            [
                c.memory_id
                for c in self.index.search_logic(
                    MemoryRetrievalQuery(scope=scope, text=text, limit=logic_cand_limit)
                )
                if (c.score or 0.0) >= policy.logic_min_sim and _is_active_sb(c.memory_id)
            ]
            if policy.logic_k > 0 and self.index is not None and hasattr(self.index, "search_logic")
            else []
        )
        if cutoff is not None:
            logic_hits = logic_hits[: min(policy.logic_k, 100)]
        stretch_hits: list[list[str]] = []
        best: list[str] = []
        stretch_sims: dict[str, float] = {}
        known_closed: dict[str, dict] = {}
        if policy.thread_locate:
            known_closed = {
                t: x for t, x in fns["threads"]().items() if x.get("summary")
            }
            if self.embedding is not None and known_closed:
                import numpy as np

                q = np.array(self._embed_cached(text))
                q_norm = float(np.linalg.norm(q))

                def near(t: str) -> float:
                    v = np.array(self._embed_cached(known_closed[t]["summary"]))
                    return float(q @ v) / (q_norm * float(np.linalg.norm(v)) or 1.0)

                stretch_sims = {t: near(t) for t in known_closed}
                best = sorted(known_closed, key=lambda t: (-stretch_sims[t], t))
            else:
                terms = set(lexical_tokens(text))
                best = sorted(
                    known_closed,
                    key=lambda t: (
                        -len(terms & set(lexical_tokens(known_closed[t]["summary"]))),
                        t,
                    ),
                )
            rel_fn = fns["relevance"]
            stretch_hits = [
                [
                    b
                    for _, b in sorted(
                        enumerate(known_closed[t]["members"]),
                        key=lambda ib: (-rel_fn(ib[1]), ib[0]),
                    )
                ]
                for t in best[: policy.thread_locate]
            ]
        ai_prio_set = set(ai_priority_records)
        raw_ranked, rrf_scores = line_read.rank_blocks_scored(
            records
            if policy.told_finds
            else list(dict.fromkeys([*ai_priority_records, *ai_rare_records, *finders])),
            lambda r: rare_owners[r]
            if r in rare_owners
            else (
                [
                    b
                    for b in owners.get(r, ())
                    if _is_human_sb(b) and _sb_allows_ai_raw(b) and _tight_can_self_anchor(b)
                ]
                if r in ai_prio_set
                else owners.get(r, ())
            ),
            sb_hits,
            policy.rrf_k,
            stretch_hits=stretch_hits,
            logic_hits=logic_hits,
            assistant_records=()
            if policy.told_finds
            else [r for r in ai_finders if r not in ai_prio_set and r not in rare_owners],
            assistant_blocks=lambda r: [
                b for b in owners.get(r, ()) if _is_human_sb(b) and _tight_can_self_anchor(b)
            ],
        )
        ranked = [b for b in raw_ranked if _is_active_sb(b)]
        # Preserve pure pre-MMR RRF ranking for Evidence Forest seeding
        rrf_ranked = list(ranked)
        base_sbs = policy.sbs
        if policy.by_stretch and policy.converge:
            # the question is placed on parts of the line; an SB in no part stands for itself
            parts = fns["threads"]()
            part_of = {b: t for t, x in parts.items() for b in x["members"]}
            located = line_read.converging_parts(
                [
                    [
                        part_of.get(b, b)
                        for r in (records if policy.told_finds else finders)
                        for b in owners.get(r, ())
                    ],
                    [part_of.get(b, b) for b in sb_hits],
                    best[: policy.thread_locate],
                    *([[part_of.get(b, b) for b in logic_hits]] if logic_hits else []),
                ],
                {t: x["origin"]["thread"] for t, x in parts.items() if x.get("origin")},
                policy.thread_locate,
                policy.rrf_k,
            )
            ranked = [
                b
                for b in dict.fromkeys(
                    m for t in located for m in (parts[t]["members"] if t in parts else [t])
                )
                if _is_active_sb(b)
            ]
            rrf_ranked = list(ranked)
            policy = replace(policy, sbs=max(1, len(ranked)))
            base_sbs = policy.sbs
        elif (
            not policy.elastic_anchors
            and policy.by_stretch
            and policy.anchors == "ranked"
            and 0.0 < policy.mmr_lambda < 1.0
            and len(rrf_ranked) > policy.sbs
        ):
            # Additive Monopoly-Relief MMR: never evict any top-`sbs` RRF anchor;
            # append up to 2 diverse cross-stretch anchors only when a stretch holds >= 3 slots.
            t_all = fns["threads"]()
            b_to_t = {b: t for t, x in t_all.items() for b in x.get("members", ())}
            top_slice = rrf_ranked[: policy.sbs]
            st_counts = collections.Counter(
                b_to_t.get(b, "") for b in top_slice if b_to_t.get(b, "")
            )
            monopoly = max(st_counts.values(), default=0)
            if monopoly >= 3:
                div = line_read.select_diverse_anchors(
                    rrf_ranked,
                    policy.sbs,
                    part_of=lambda b: b_to_t.get(b, ""),
                    step_text=lambda b: fns["step"](b).text,
                    similarity=fns["similarity"],
                    settled_with=fns["successors"],
                    mmr_lambda=policy.mmr_lambda,
                    dup_sim=policy.mmr_dup_sim,
                    rrf_k=policy.rrf_k,
                )
                top_set = set(top_slice)
                extra_div = [b for b in div[: policy.sbs] if b not in top_set][
                    : min(2, monopoly - 2)
                ]
                if extra_div:
                    extra_set = set(extra_div)
                    ranked = [
                        *top_slice,
                        *extra_div,
                        *(b for b in rrf_ranked[policy.sbs :] if b not in extra_set),
                    ]
                    policy = replace(policy, sbs=policy.sbs + len(extra_div))
        # Always mark diversified=True and pass precomputed `sealed` to compose_within
        fns = {**fns, "diversified": True, "sealed": (sealed_blocks, sealed_records)}
        person = {r for r in records if not _is_ai_rec(r)}
        ownerless = [r for r in records if not owners[r] and not _is_compiled_ai_filler(r)]
        # of the assistant's words only the paragraphs hit, under their SB (design 3, 11-09)
        told = {r for r in records if r not in person and owners[r]}
        given = [r for r in records if r in person or r in ownerless or r in told]
        hits = records if policy.told_finds else finders
        human_hit_bs = list(dict.fromkeys(b for r in hits for b in owners[r]))
        hit_blocks = (
            list(
                dict.fromkeys(
                    [
                        *ai_rare_bs,
                        *human_hit_bs[:3],
                        *ai_priority_joint,
                        *human_hit_bs[3:],
                        *ai_top_joint,
                    ]
                )
            )
            if policy.hit_anchors
            else []
        )
        hit_blocks = [b for b in hit_blocks if _is_active_sb(b)]
        if policy.hit_anchor_k > 0 and policy.anchors != "hits":
            hit_blocks = hit_blocks[: policy.hit_anchor_k]
        elastic_applied = False
        if policy.elastic_anchors:
            drill_candidates: list[str] = []
            if (
                policy.stretch_drill_k > 0
                and policy.thread_locate > 0
                and best
                and stretch_sims
            ):
                best_stretch_sim = stretch_sims.get(best[0], 0.0)
                if best_stretch_sim > 0.0:
                    rel_fn = fns["relevance"]
                    for tid in best[:2]:
                        if stretch_sims.get(tid, 0.0) < 0.75 * best_stretch_sim:
                            continue
                        raw_members = known_closed[tid].get("members") or ()
                        if not raw_members or len(raw_members) > 12:
                            continue
                        active_members = [
                            b
                            for b in raw_members
                            if _is_active_sb(b) and b not in sealed_blocks
                        ]
                        if not active_members:
                            continue
                        ranked_members = sorted(
                            enumerate(active_members),
                            key=lambda ib: (-rel_fn(ib[1]), ib[0]),
                        )
                        for _, b in ranked_members[: policy.stretch_drill_k]:
                            if b not in drill_candidates:
                                drill_candidates.append(b)
            _, closure = line_read.select_elastic_anchors(
                text,
                ranked,
                hit_blocks,
                policy=policy,
                step=fns["step"],
                sources=fns["sources"],
                pointers=fns["pointers"],
                message=fns["message"],
                parents=fns["parents"],
                children=fns["children"],
                successors=fns["successors"],
                conflicts=fns["conflicts"],
                relevance=fns["relevance"],
                rrf_scores=rrf_scores,
                priority_anchors=ai_priority_joint[:1],
                sealed_blocks=sealed_blocks,
                threads=fns["threads"],
                drill_candidates=drill_candidates,
            )
            closure = [b for b in closure if _is_active_sb(b)]
            closure_set = set(closure)
            ranked = closure
            hit_blocks = [b for b in hit_blocks if b in closure_set]
            direct_found = set(closure)
            found = set(closure)
            elastic_applied = True
        else:
            direct_found = set(ranked[: policy.sbs]) | set(hit_blocks)
            found = set(direct_found)
            if policy.by_stretch:  # the SBs found are counted once: top ``sbs`` of the ranking
                if not policy.converge and best:
                    m0 = [
                        b
                        for b in known_closed[best[0]]["members"]
                        if _is_active_sb(b)
                    ]
                    in_m0 = len(found & set(m0))
                    if (2 <= len(m0) <= 4 and in_m0 >= 2) or (
                        len(m0) > 4 and in_m0 * 4 >= len(m0) * 3
                    ):
                        for b in m0:
                            if b not in found:
                                found.add(b)
                                hit_blocks.append(b)
            found.update(
                s for b in direct_found for s in fns["successors"](b) if _is_active_sb(s)
            )
            found.update(
                c for b in direct_found for c in fns["conflicts"](b) if _is_active_sb(c)
            )
        if not policy.told_finds and found:
            ai_ok_direct = {b for b in found if b not in sealed_blocks and _sb_allows_ai_raw(b)}
            if ai_ok_direct:
                raw_places_map = self.source.places(user_id)
                places_map = (
                    raw_places_map
                    if visible_records is None
                    else {r: pos for r, pos in raw_places_map.items() if r in visible_records}
                )
                by_place = {pos: rec for rec, pos in places_map.items()}
                for b in ai_ok_direct:
                    mem = _get_mem(b)
                    if mem is None:
                        continue
                    refs = [sr.record_id for sr in mem.provenance.source_refs]
                    if any(_is_ai_rec(r) for r in refs):
                        continue
                    hu_places = [
                        places_map[r]
                        for r in refs
                        if not _is_ai_rec(r) and r in places_map
                    ]
                    if not hu_places:
                        continue
                    sess_num, last_seq = max(hu_places, key=lambda x: x[1])
                    r_next = by_place.get((sess_num, last_seq + 1))
                    if (
                        r_next is not None
                        and r_next not in sealed_records
                        and _is_ai_rec(r_next)
                        and not self._blocks_by_record.get(r_next)
                    ):
                        orphan_ai_host.setdefault(r_next, (b,))
            sub_ai = (
                self.raw.search(
                    user_id,
                    text,
                    min(max(policy.raw_k * 2, 20), 100),
                    allow=lambda u: (
                        visible_records is None or u.record_id in visible_records
                    )
                    and _is_ai_rec(u.record_id)
                    and u.record_id not in sealed_records
                    and bool(
                        ai_ok_direct
                        & (set(_owners_fast(u)) | set(orphan_ai_host.get(u.record_id, ())))
                    ),
                )
                if ai_ok_direct
                else []
            )
            for unit, _ in sub_ai:
                r = unit.record_id
                if r in sealed_records:
                    continue
                u_bs = list(
                    dict.fromkeys([*_owners_fast(unit), *orphan_ai_host.get(r, ())])
                )
                matched_bs = [
                    b for b in u_bs if b in ai_ok_direct and b not in sealed_blocks
                ]
                if not matched_bs:
                    continue
                elig_bs = [
                    b for b in matched_bs if not _is_tight_q(b) and ai_per_sb.get(b, 0) < 2
                ]
                if elig_bs and ai_per_rec.get(r, 0) < 2:
                    ai_per_rec[r] = ai_per_rec.get(r, 0) + 1
                    for b in elig_bs:
                        ai_per_sb[b] = ai_per_sb.get(b, 0) + 1
                    _record_unit(unit)
                    if r in owners:
                        for b in elig_bs:
                            if b not in owners[r]:
                                owners[r].append(b)
                        if r not in given:
                            told.add(r)
                            given.append(r)
        if policy.by_stretch:
            given = [
                r
                for r in given
                if r not in sealed_records and (r in ownerless or found & set(owners[r]))
            ]
        elif sealed_records:
            given = [r for r in given if r not in sealed_records]
            ownerless = [r for r in ownerless if r not in sealed_records]
        return {
            "ranked": ranked,
            "rrf_ranked": rrf_ranked,
            "rrf_scores": rrf_scores,
            "priority_anchors": ai_priority_joint[:1],
            "elastic_applied": elastic_applied,
            "base_sbs": base_sbs,
            "given": given,
            "chars": chars,
            "ownerless": ownerless,
            "hit_blocks": hit_blocks,
            "owners": owners,
            "orphan_ai_host": orphan_ai_host,
            "fns": fns,
            "policy": policy,
            "is_ai_rec": _is_ai_rec,
            "sealed": (sealed_blocks, sealed_records),
            "pre_seal_hits": (pre_seal_raw_rank, pre_seal_sb_rank),
        }

    def _select_pathb(
        self,
        scope,
        user_id: str,
        text: str,
        ranked: list[str],
        hit_blocks: list[str],
        fns: dict,
        policy,
        *,
        base_sbs: int | None = None,
        cutoff: datetime | None = None,
        cctx: dict | None = None,
    ) -> tuple[list[str], list[str], object]:
        """Build/reuse CSLS multi-relational space and run horizon-gated Evidence Forest."""
        if policy.pathb_skeleton_chars <= 0 or self.index is None:
            return [], [], None
        from mr_mem_aml import line_read
        from mr_mem_aml.pathb import (
            build_two_scale_space,
            select_evidence_forest,
            select_skeleton,
        )

        visible_records: set[str] | None = None if cctx is None else cctx["visible_records"]
        active_at_cutoff: set[str] | None = None if cctx is None else cctx["active_ids"]

        sbs_limit = base_sbs if base_sbs is not None else policy.sbs
        direct_found = set(ranked[:sbs_limit]) | set(hit_blocks)

        user_gen = self._user_generation.get(user_id, 0)
        if (
            policy.pathb_mode == "forest"
            and not policy.pathb_backfill
            and policy.pathb_min_history_chars > 0
        ):
            raw_places_map = self.source.places(user_id)
            places_map = (
                raw_places_map
                if visible_records is None
                else {r: pos for r, pos in raw_places_map.items() if r in visible_records}
            )
            if cutoff is None:
                hist_store = self.__dict__.setdefault("_hist_chars_cache", {})
                h_key = (user_id, user_gen, len(places_map))
                hist_chars = hist_store.get(h_key)
                if hist_chars is None:
                    for old_k in [k for k in hist_store if k[0] == user_id]:
                        hist_store.pop(old_k, None)
                    if len(hist_store) >= 64:
                        hist_store.pop(next(iter(hist_store)), None)
                    hist_chars = sum(
                        len(m.content)
                        for rid in places_map
                        if (m := self.source.message_by_record(rid)) is not None
                    )
                    hist_store[h_key] = hist_chars
            else:
                hist_chars = sum(
                    len(m.content)
                    for rid in places_map
                    if (m := self.source.message_by_record(rid)) is not None
                )
            activate = (
                hist_chars >= policy.pathb_min_history_chars
                or line_read.is_chronological_query(text)
                or len(direct_found) < 5
            )
            if not activate:
                return [], [], None

        cache_key = (
            user_id,
            user_gen,
            policy.pathb_sb_k,
            policy.pathb_sb_min_sim,
            policy.pathb_stretch_k,
            policy.pathb_stretch_min_sim,
        )
        cached = self._pathb_cache.get(cache_key) if cutoff is None else None
        if cached is None:
            raw_vecs = self.index.vectors_for_scope(scope)
            vecs = (
                raw_vecs
                if active_at_cutoff is None
                else {mid: v for mid, v in raw_vecs.items() if mid in active_at_cutoff}
            )
            sb_order: dict[str, int] = {}
            sb_texts: dict[str, str] = {}
            sb_parents_map: dict[str, list[str]] = {}
            sb_settled_map: dict[str, list[str]] = {}
            sealed_sbs: set[str] = set()
            parents_fn = fns["parents"]
            succ_fn = fns["successors"]
            for mid in vecs:
                m = self.core.canonical.get(mid)
                if m is None:
                    continue
                seqs = self.source.seqs_of(r.record_id for r in m.provenance.source_refs)
                sb_order[mid] = min(seqs) if seqs else 0
                attrs = dict(m.attributes)
                first_line = m.content.split("\n")[0]
                if attrs.get("holder") != "assistant" and line_read.FORGOT.search(first_line):
                    sealed_sbs.add(mid)
                snippets: list[str] = [self._wake_lex_text(m)]
                ptr = self._pointers.get(mid) or {}
                own_map = ptr.get("own")
                for ref in m.provenance.source_refs[:2]:
                    rec_id = ref.record_id
                    src_msg = self.source.message_by_record(rec_id)
                    if src_msg is None or src_msg.role != "user":
                        continue
                    if own_map is not None:
                        sp = own_map.get(rec_id)
                        if sp == []:
                            continue
                        raw_part = (
                            src_msg.content[:320]
                            if sp is None
                            else line_read.cut_chars(src_msg.content, sp)[:320]
                        )
                    else:
                        raw_part = src_msg.content[:320]
                    if raw_part:
                        snippets.append(raw_part)
                sb_texts[mid] = " ".join(snippets)
                ps = [p for p in parents_fn(mid) if p in vecs]
                if ps:
                    sb_parents_map[mid] = ps
                ss = [s for s in succ_fn(mid) if s in vecs]
                if ss:
                    sb_settled_map[mid] = ss
            space = build_two_scale_space(
                vecs,
                sb_order,
                fns["threads"](),
                sb_k=policy.pathb_sb_k,
                sb_min_sim=policy.pathb_sb_min_sim,
                stretch_k=policy.pathb_stretch_k,
                stretch_min_sim=policy.pathb_stretch_min_sim,
                sb_texts=sb_texts,
                sb_parents=sb_parents_map,
                sb_settled_by=sb_settled_map,
                sealed_sbs=sealed_sbs,
            )
            if cutoff is None:
                if len(self._pathb_cache) >= 64:
                    self._pathb_cache.pop(next(iter(self._pathb_cache)), None)
                self._pathb_cache[cache_key] = (space, sb_order)
        else:
            space, sb_order = cached

        found_set = set(direct_found) | {
            s for b in direct_found for s in fns["successors"](b)
        }

        def sb_line_len(mid: str) -> int:
            m = self.core.canonical.get(mid)
            if m is None:
                return 0
            return len(m.content.split("\n")[0]) + 15

        threads_map = fns["threads"]()

        def unit_hdr_len(unit_id: str) -> int:
            info = threads_map.get(unit_id)
            if not info:
                return 0
            return len(str(info.get("summary") or "")) + 140

        if policy.pathb_mode == "forest" and not policy.pathb_backfill:
            import numpy as np

            fast_rel = fns["relevance"]
            if self.embedding is not None and space.vecs:
                qv = np.asarray(self._embed_cached(text), dtype=np.float32)
                qn = float(np.linalg.norm(qv))
                if qn > 0.0:
                    qv = qv / qn
                    fast_rel = lambda mid, _qv=qv, _vs=space.vecs, _fb=fns["relevance"]: (  # noqa: E731
                        float(_qv @ _vs[mid]) if mid in _vs else _fb(mid)
                    )

            max_prom = policy.pathb_max_promoted if policy.pathb_raw_chars > 0 else 0
            forest = select_evidence_forest(
                space,
                ranked,
                found_set,
                sb_line_len,
                sb_order,
                char_budget=policy.pathb_skeleton_chars,
                cross_share=policy.pathb_cross_share,
                max_promoted=max_prom,
                unit_header_len=unit_hdr_len,
                relevance=fast_rel,
            )
            promoted_raw: list[str] = []
            for mid in forest.promoted_raw:
                mem = self.core.canonical.get(mid)
                if mem is None:
                    continue
                attrs = dict(mem.attributes)
                if attrs.get("holder") in ("assistant", "other"):
                    continue
                if attrs.get("stance") in ("hypothetical",):
                    continue
                promoted_raw.append(mid)
            # Return tree_of=None so compose runs unified chronology="auto" without preemption
            return forest.selected, promoted_raw, None

        extra_skeleton = select_skeleton(
            space,
            ranked,
            found_set,
            sb_line_len,
            sb_order,
            char_budget=policy.pathb_skeleton_chars,
            tree_seeds=policy.pathb_tree_seeds,
            backfill_ranked=policy.pathb_backfill,
            unit_header_len=unit_hdr_len,
            relevance=fns["relevance"],
            mode="legacy",
        )
        return extra_skeleton, [], (space.tree_of_sb if extra_skeleton else None)

    def _line_read_pieces(
        self,
        scope,
        user_id: str,
        text: str,
        policy,
        *,
        single_item=False,
        cutoff: datetime | None = None,
        cctx: dict | None = None,
        policy_profile: str = "aml_benchmark",
    ) -> list[dict]:
        """The readout as designed (5.5, user 11-13). Up: the raw search hits pieces, a piece
        brings its SB by the index. Down: an SB that was found brings the person's own words it
        points to. By the message's nature: the assistant's words are not given, its SB says
        what it said; pasted text is left out. The stretch summaries nearest the question lift
        their SBs (where in the history to look)."""
        from mr_mem_aml import line_read

        sel = self._select_piece_hits(
            scope, user_id, text, policy, cutoff=cutoff, cctx=cctx
        )
        ranked = sel["ranked"]
        rrf_ranked = sel["rrf_ranked"]
        base_sbs = sel["base_sbs"]
        given = sel["given"]
        chars = sel["chars"]
        ownerless = sel["ownerless"]
        hit_blocks = sel["hit_blocks"]
        owners = sel["owners"]
        orphan_ai_host = sel["orphan_ai_host"]
        fns = sel["fns"]
        policy = sel["policy"]
        extra_skeleton, promoted_raw_sbs, tree_of = self._select_pathb(
            scope,
            user_id,
            text,
            rrf_ranked,
            hit_blocks,
            fns,
            policy,
            base_sbs=base_sbs,
            cutoff=cutoff,
            cctx=cctx,
        )
        fallback_blocks_of = fns["blocks_of"]
        return line_read.compose_within(
            text,
            ranked,
            given,
            fill_records=given,
            hit_chars={r: chars[r] for r in given},
            uncompiled_records=ownerless,
            lang=self.language_of(user_id),
            policy=policy,
            hit_blocks=hit_blocks,
            extra_skeleton=extra_skeleton,
            promoted_raw_sbs=promoted_raw_sbs,
            tree_of=tree_of,
            single_item=single_item,
            rrf_scores=sel.get("rrf_scores"),
            priority_anchors=sel.get("priority_anchors", ()),
            elastic_applied=bool(sel.get("elastic_applied", False)),
            pre_seal_hits=sel.get("pre_seal_hits"),
            policy_profile=policy_profile,
            **{
                **fns,
                "blocks_of": lambda r: orphan_ai_host[r]
                if r in orphan_ai_host
                else owners.get(r, fallback_blocks_of(r)),
            },
        )

    def _line_read(
        self,
        scope,
        user_id: str,
        text: str,
        *,
        single_item=False,
        profile: str | None = None,
        policy_overrides: dict | None = None,
        cutoff: datetime | None = None,
        policy_profile: str = "aml_benchmark",
    ) -> list[dict]:
        """Readout by the upward index (line_read.py): raw hits -> SBs -> the Line around them,
        plus raw snippets. Owner thread: reads the source, canonical and Line stores."""
        from mr_mem.memory.retrieval import MemoryRetrievalQuery
        from mr_mem_aml import line_read

        policy = self._read_policy(profile=profile)
        if policy_overrides:
            policy = replace(policy, **policy_overrides)
        cctx = self._cutoff_context(scope, user_id, cutoff) if cutoff is not None else None
        if self.config.raw_pieces:
            if cutoff is None and policy_profile == "aml_benchmark":
                return self._line_read_pieces(
                    scope, user_id, text, policy, single_item=single_item
                )
            if cutoff is None:
                return self._line_read_pieces(
                    scope,
                    user_id,
                    text,
                    policy,
                    single_item=single_item,
                    policy_profile=policy_profile,
                )
            return self._line_read_pieces(
                scope,
                user_id,
                text,
                policy,
                single_item=single_item,
                cutoff=cutoff,
                cctx=cctx,
                policy_profile=policy_profile,
            )
        visible_records: set[str] | None = None if cctx is None else cctx["visible_records"]
        active_at_cutoff: set[str] | None = None if cctx is None else cctx["active_ids"]
        # P1's raw list: its head finds the anchors; with raw_fill the whole list backs the Lines up
        # (LCE shares P1's evidence: what the Lines do not cover is still given, as P1 gives it)
        pool = self._raw_records(user_id, text, policy, visible_records=visible_records)
        # the parts of a message its hits are (raw_split): record -> paragraphs, None = whole
        hit_parts: dict[str, set[int] | None] = {}
        if policy.raw_near:
            records = []
            for u, _ in self.raw.near(user_id, text, policy.raw_near):
                if visible_records is not None and u.record_id not in visible_records:
                    continue
                if u.record_id not in hit_parts:
                    records.append(u.record_id)
                    hit_parts[u.record_id] = set(u.paras) if u.paras else None
                elif hit_parts[u.record_id] is not None:
                    hit_parts[u.record_id] = (
                        hit_parts[u.record_id] | set(u.paras) if u.paras else None
                    )
        else:
            records = pool[: policy.raw_k]
        fused_blocks: list[str] | None = None
        if policy.fuse_near and self.embedding is not None:
            fused_blocks, records, hit_parts = self._fuse(
                user_id,
                text,
                policy.fuse_near,
                visible_records=visible_records,
                active_at_cutoff=active_at_cutoff,
            )
        if policy.judge and self.decision is not None and records:
            # the decision model judges each raw hit alone (with its time and its SB); a hit it
            # drops brings no SB as an anchor (experimental, 11-08: calls on the owner thread)
            cards = []
            for r in records:
                m = self.source.message_by_record(r)
                blocks = [
                    b
                    for b in self._blocks_by_record.get(r, ())
                    if active_at_cutoff is None or b in active_at_cutoff
                ]
                sb = next((c.content for b in blocks if (c := self.core.canonical.get(b))), "")
                at = (
                    (m.occurred_at + timedelta(minutes=policy.tz_minutes)).strftime("%Y-%m-%d")
                    if self.source.time_given(r)
                    else "unknown"
                )
                who = m.speaker or ("User" if m.role == "user" else "Assistant")
                cards.append(
                    f"时间: {at}"
                    + chr(10)
                    + f"所属 SB: {sb[:1200] or '(无)'}"
                    + chr(10)
                    + f"{who}: {line_read.cut(m.content, hit_parts.get(r))[:3000]}"
                )
            try:
                score = dict(
                    zip(records, self.decision.rank(text, cards, total=900.0), strict=True)
                )
                records = [r for r in records if score[r] >= policy.judge] or records[:1]
            except Exception as exc:  # degrade to the search's own hits
                log.warning("decision judge skipped (%s)", type(exc).__name__)
        sb_search = None if self.index is None else self.index.retrieval()
        # HyDE: a hypothetical passage searched beside the question
        if self.config.hyde == "augmented":
            hypo = self._hyde_passage(text)
            if hypo:
                from mr_mem.memory.providers.hybrid import HyDEAugmentedProvider

                hyde_hits = (
                    self.raw.search(user_id, hypo, policy.raw_k)
                    if visible_records is None
                    else self.raw.search(
                        user_id,
                        hypo,
                        policy.raw_k,
                        allow=lambda u: u.record_id in visible_records,
                    )
                )
                extra = [u.record_id for u, _ in hyde_hits]
                score: dict[str, float] = {}
                for ranked_ in (records, extra):
                    for n, r in enumerate(dict.fromkeys(ranked_)):
                        score[r] = score.get(r, 0.0) + 1.0 / (60 + n + 1)
                records = sorted(score, key=lambda r: -score[r])[: policy.raw_k]
                if sb_search is not None:
                    sb_search = HyDEAugmentedProvider(sb_search, _FixedExpander(hypo))

        def _is_active_legacy(mid: str) -> bool:
            if active_at_cutoff is not None:
                return mid in active_at_cutoff
            m = self.core.canonical.get(mid)
            return m is not None and m.lifecycle is MemoryLifecycle.ACTIVE

        sb_cand_limit = 100 if cutoff is not None else min(policy.sb_k, 100)
        sb_hits = (
            []
            if sb_search is None
            else [
                c.memory_id
                for c in sb_search.search(
                    MemoryRetrievalQuery(scope=scope, text=text, limit=sb_cand_limit)
                )
                if _is_active_legacy(c.memory_id)
            ]
        )
        if cutoff is not None:
            sb_hits = sb_hits[: min(policy.sb_k, 100)]
        logic_cand_limit = 100 if cutoff is not None else min(policy.logic_k, 100)
        logic_hits = (
            [
                c.memory_id
                for c in self.index.search_logic(
                    MemoryRetrievalQuery(scope=scope, text=text, limit=logic_cand_limit)
                )
                if (c.score or 0.0) >= policy.logic_min_sim and _is_active_legacy(c.memory_id)
            ]
            if policy.logic_k > 0 and self.index is not None and hasattr(self.index, "search_logic")
            else []
        )
        if cutoff is not None:
            logic_hits = logic_hits[: min(policy.logic_k, 100)]
        fns = self._read_fns(scope, user_id, text, cutoff=cutoff, cctx=cctx)
        relevance = fns["relevance"]

        raw_ranked, rrf_scores = line_read.rank_blocks_scored(
            records,
            lambda r: [b for b in self._blocks_by_record.get(r, ()) if _is_active_legacy(b)],
            sb_hits,
            policy.rrf_k,
            closest=lambda blocks: max(blocks, key=relevance),
            logic_hits=logic_hits,
        )
        ranked = [b for b in raw_ranked if _is_active_legacy(b)]
        if fused_blocks is not None:  # the fused SBs are the anchors, best first
            policy = replace(policy, anchors="hits")
        hit_blocks = (
            [b for b in fused_blocks if _is_active_legacy(b)]
            if fused_blocks is not None
            else [
                max(blocks, key=relevance)
                for r in (records if policy.hit_anchors else ())
                if (
                    blocks := [
                        b for b in self._blocks_by_record.get(r, ()) if _is_active_legacy(b)
                    ]
                )
            ]
        )
        if fused_blocks is None and policy.hit_anchor_k > 0 and policy.anchors != "hits":
            hit_blocks = list(dict.fromkeys(hit_blocks))[: policy.hit_anchor_k]
        return line_read.compose_within(
            text,
            ranked,
            records,
            fill_records=pool,
            hit_parts=hit_parts,
            uncompiled_records=[
                r
                for r in records
                if not any(
                    _is_active_legacy(b)
                    if active_at_cutoff is not None
                    else self.core.canonical.get(b)
                    for b in self._blocks_by_record.get(r, ())
                )
            ],
            lang=self.language_of(user_id),
            policy=policy,
            hit_blocks=hit_blocks,
            single_item=single_item,
            rrf_scores=rrf_scores,
            policy_profile=policy_profile,
            **fns,
        )


def _within(items: list[dict], limit: int) -> list[dict]:
    """At most ``limit`` items (AML: more than top_k fails the contract). Evict stretch summaries
    first (furthest first), then lowest-relevance non-protected items (preserving ``standing``,
    rank-#0 anchors, and settled-tail groups so chronological ordering never drops latest state
    updates), falling back to tail eviction only when every remaining item is protected."""
    items = list(items)
    while len(items) > limit:
        far = [n for n, i in enumerate(items) if str(i["id"]).startswith("thread:")]
        if far:
            items.pop(far[-1])
            continue
        evictable = [
            n
            for n, i in enumerate(items)
            if i.get("id") != "standing" and not i.get("_protect")
        ]
        if evictable:
            victim = max(
                evictable,
                key=lambda n: (
                    items[n].get("_evict_rank", -items[n].get("score", 0.0)),
                    n,
                ),
            )
            items.pop(victim)
            continue
        non_standing = [n for n, i in enumerate(items) if i.get("id") != "standing"]
        items.pop(non_standing[-1] if non_standing else len(items) - 1)
    return items


class _FixedExpander:
    """A HyDE expander that hands back a passage already written for this query."""

    def __init__(self, passage: str) -> None:
        self._passage = passage

    def expand(self, query: str) -> str:
        return self._passage
