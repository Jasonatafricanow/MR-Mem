"""Raw-message retrieval: the P1 baseline inside the Path A runtime.

Every Add message becomes one searchable unit ("User: ..." / "Assistant: ...",
split at 16,000 UTF-8 bytes, de-duplicated within the request), indexed by BM25
(k1=1.5, b=0.75) and a dense embedding, fused by MR-Mem's core
``HybridRRFProvider`` with a 200-candidate pool per arm and rrf_k=60. This is the
protocol of the P1 baseline run (mr-mem-aml-adapter 07914e7), so Path A reads on
top of exactly the evidence list P1 returns and the difference between the two
is the projections alone.

Units keep the record id of their message: that is the upward link from a raw
hit to the SemanticBlocks compiled from the same message (and from there to
Threads and LCE lines).
"""

from __future__ import annotations

import math
import threading
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in zero-dep BM25-only embedded MCP mode
    np = None  # type: ignore[assignment]

from mr_mem.memory.providers.bm25 import lexical_tokens
from mr_mem.memory.providers.hybrid import HybridRRFProvider, RetrievalArm
from mr_mem.memory.retrieval import MemoryRetrievalQuery, RetrievedMemoryCandidate

MAX_CONTENT_BYTES = 16_000
DENSE_MAX_CHARS = 32_000


def split_content(text: str, *, max_bytes: int = MAX_CONTENT_BYTES) -> list[str]:
    """Same split as the P1 adapter (mr_mem_aml.chunking.split_content there)."""
    if not text.strip():
        return []
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(encoded):
        end = min(start + max_bytes, len(encoded))
        while end > start and (encoded[end - 1] & 0xC0) == 0x80:
            end -= 1
        if end <= start:
            end = min(start + max_bytes, len(encoded))
        piece = encoded[start:end].decode("utf-8", errors="ignore").strip()
        if piece:
            chunks.append(piece)
        start = end
    return chunks


@dataclass(frozen=True, slots=True)
class RawUnit:
    unit_id: str
    user_id: str
    text: str
    record_id: str
    occurred_at: datetime
    paras: tuple[int, ...] | None = None  # the paragraphs (1-based) a part of a message holds
    # a piece of a compiled message (design 5.5): the SBs it belongs to and where it sits in
    # the message (character spans; None: the whole message)
    blocks: tuple[str, ...] = ()
    spans: tuple[tuple[int, int], ...] | None = None


RAW_PART_CHARS = 300  # a part of a long message: its paragraphs joined until this long
GAP = chr(10) * 2  # between paragraphs


def _pieces(pairs):
    """(index of the message, unit text) per unit, from (role, content[, speaker]) in order."""
    from mr_mem_aml.source_store import named_speaker

    seen: set[str] = set()
    for n, item in enumerate(pairs):
        role, content = item[0], item[1]
        spk = named_speaker(item[2]) if len(item) > 2 else ""
        label = spk or ("User" if role == "user" else "Assistant")
        for piece in split_content(f"{label}: {content}"):
            if piece not in seen:
                seen.add(piece)
                yield n, piece


def _parts(content: str, split: int) -> list[tuple[str, tuple[int, ...] | None]]:
    """A message as indexed: whole, or when longer than ``split`` its paragraphs (as step 1 and
    the readout number them) joined in order until each part reaches RAW_PART_CHARS."""
    from mr_mem_aml.moves import paragraphs

    paras = paragraphs(content) if split and len(content) > split else []
    if len(paras) < 2:
        return [(content, None)]
    out, cur, nums = [], [], []
    for k, p in enumerate(paras, 1):
        cur.append(p)
        nums.append(k)
        if sum(len(x) for x in cur) >= RAW_PART_CHARS:
            out.append((GAP.join(cur), tuple(nums)))
            cur, nums = [], []
    if cur:  # a short tail joins the part before it
        if out:
            text, before = out.pop()
            out.append((text + GAP + GAP.join(cur), before + tuple(nums)))
        else:
            out.append((GAP.join(cur), tuple(nums)))
    return out


def reply_parts(content: str, regions) -> list[tuple[tuple[int, int], ...]]:
    """A long reply inside ``regions`` (character spans) as its paragraphs, joined in order until
    each part reaches RAW_PART_CHARS: the spans of each part. So a hit is the paragraphs the
    question is on, not the whole reply (design 3, 11-09: only the paragraphs hit are given)."""
    import re

    paras: list[tuple[int, int]] = []
    for a, z in regions:
        chunk = content[a:z]
        reg_paras: list[tuple[int, int]] = []
        at = a
        for gap in re.finditer(r"\n[ \t]*\n\s*", chunk):
            if content[at : a + gap.start()].strip():
                reg_paras.append((at, a + gap.start()))
            at = a + gap.end()
        if content[at:z].strip():
            reg_paras.append((at, z))
        if len(reg_paras) == 1 and "```" not in chunk and z - a > RAW_PART_CHARS and "\n" in chunk:
            line_paras: list[tuple[int, int]] = []
            lat = a
            for nl in re.finditer(r"\r?\n+", chunk):
                if content[lat : a + nl.start()].strip():
                    line_paras.append((lat, a + nl.start()))
                lat = a + nl.end()
            if content[lat:z].strip():
                line_paras.append((lat, z))
            if len(line_paras) >= 2:
                reg_paras = line_paras
        paras.extend(reg_paras)
    out: list[list[tuple[int, int]]] = []
    cur: list[tuple[int, int]] = []
    for p in paras:
        cur.append(p)
        if sum(e - b for b, e in cur) >= RAW_PART_CHARS:
            out.append(cur)
            cur = []
    if cur:  # a short tail joins the part before it
        if out:
            out[-1] += cur
        else:
            out.append(cur)
    return [tuple(x) for x in out]


def units_for(request_id: str, messages, split: int = 0) -> list[RawUnit]:
    """P1 unit construction for one Add request (messages in request order); with ``split``, a
    long message as its parts (_parts)."""
    from mr_mem_aml.source_store import named_speaker

    if not split:
        out: list[RawUnit] = []
        for n, piece in _pieces(
            (m.role, m.content, getattr(m, "speaker", "")) for m in messages
        ):
            message = messages[n]
            out.append(
                RawUnit(
                    f"raw:{request_id}:{len(out)}",
                    message.user_id,
                    piece,
                    message.record_id,
                    message.occurred_at,
                )
            )
        return out
    out = []
    for message in messages:
        spk = named_speaker(getattr(message, "speaker", ""))
        label = spk or ("User" if message.role == "user" else "Assistant")
        for text, paras in _parts(message.content, split):
            for piece in split_content(f"{label}: {text}"):
                out.append(
                    RawUnit(
                        f"raw:{request_id}:{len(out)}",
                        message.user_id,
                        piece,
                        message.record_id,
                        message.occurred_at,
                        paras,
                    )
                )
    return out


def unit_texts(messages: list[dict]) -> list[str]:
    """The texts ``add`` embeds for the units of an Add's validated messages."""
    return [
        p[:DENSE_MAX_CHARS]
        for _, p in _pieces((m["role"], m["content"], m.get("speaker", "")) for m in messages)
    ]


class _UserIndex:
    def __init__(self) -> None:
        self.units: dict[str, RawUnit] = {}
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.ids: list[str] = []
        self.vectors: np.ndarray | None = None


class RawArm:
    def __init__(
        self, embedding=None, *, rrf_k: int = 60, pool: int = 200, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.embedding = embedding
        self.pool = pool
        self.k1, self.b = k1, b
        self._lock = threading.RLock()
        self._users: dict[str, _UserIndex] = defaultdict(_UserIndex)
        self._by_id: dict[str, RawUnit] = {}
        self._of_record: dict[str, set[str]] = defaultdict(set)  # message -> its units
        arms = [RetrievalArm("bm25", _Arm(self, self._bm25))]
        if embedding is not None:
            arms.append(RetrievalArm("dense", _Arm(self, self._dense)))
        self._fused = HybridRRFProvider(tuple(arms), rrf_k=rrf_k) if len(arms) > 1 else None

    # -- write ------------------------------------------------------------

    def add(self, units: list[RawUnit]) -> None:
        """Index units not indexed yet. The vectors are fetched first and the unit is registered
        (BM25 and vector together) only then: a unit registered before a failed embedding call
        was skipped by the retried Add and never got its vector in this process."""
        with self._lock:
            fresh = [
                u
                for u in dict((u.unit_id, u) for u in units).values()
                if u.unit_id not in self._users[u.user_id].units
            ]
        if not fresh:
            return
        matrix = None
        if self.embedding is not None:
            if np is None:
                raise RuntimeError("Dense embeddings require numpy (install mr-mem[aml]).")
            texts = [u.text[:DENSE_MAX_CHARS] for u in fresh]
            if hasattr(self.embedding, "embed_many"):
                matrix = np.asarray(self.embedding.embed_many(texts), dtype=np.float32)
            else:
                matrix = np.asarray([self.embedding.embed(t) for t in texts], dtype=np.float32)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        self.add_vectors(fresh, matrix)

    def add_vectors(self, fresh: list[RawUnit], matrix: np.ndarray | None) -> None:
        """Index units whose unit vectors are already known (``matrix`` row per unit)."""
        with self._lock:
            rows: dict[str, list] = defaultdict(list)
            for n, unit in enumerate(fresh):
                index = self._users[unit.user_id]
                if unit.unit_id in index.units:  # indexed meanwhile by another call
                    continue
                freqs = Counter(lexical_tokens(unit.text))
                index.units[unit.unit_id] = unit
                self._by_id[unit.unit_id] = unit
                self._of_record[unit.record_id].add(unit.unit_id)
                length = sum(freqs.values())
                if length:
                    index.lengths[unit.unit_id] = length
                    for term, tf in freqs.items():
                        index.postings[term][unit.unit_id] = tf
                if matrix is not None:
                    index.ids.append(unit.unit_id)
                    rows[unit.user_id].append(matrix[n])
            for user_id, got in rows.items():  # one copy per call, not one per row
                if np is None:
                    raise RuntimeError("Dense vectors require numpy (install mr-mem[aml]).")
                index = self._users[user_id]
                block = np.vstack(got)
                index.vectors = (
                    block if index.vectors is None else np.vstack([index.vectors, block])
                )

    def remove_record(self, record_id: str) -> None:
        """Take a message's units out (its pieces replace them once it is compiled)."""
        with self._lock:
            gone = self._of_record.pop(record_id, set())
            for user_id in {self._by_id[u].user_id for u in gone if u in self._by_id}:
                index = self._users[user_id]
                for unit_id in gone:
                    unit = index.units.pop(unit_id, None)
                    if unit is None:
                        continue
                    index.lengths.pop(unit_id, None)
                    for term in set(lexical_tokens(unit.text)):
                        posting = index.postings.get(term)
                        if posting is not None:
                            posting.pop(unit_id, None)
                            if not posting:
                                del index.postings[term]
                if index.vectors is not None and index.ids:
                    keep = [n for n, u in enumerate(index.ids) if u not in gone]
                    if len(keep) != len(index.ids):
                        index.vectors = index.vectors[keep] if keep else None
                        index.ids = [index.ids[n] for n in keep]
            for unit_id in gone:
                self._by_id.pop(unit_id, None)

    def remove_records(self, record_ids: Collection[str]) -> int:
        """Physically remove all indexed units belonging to any record_id in ``record_ids``."""
        targets = set(record_ids)
        if not targets:
            return 0
        with self._lock:
            gone: set[str] = set()
            for rid in targets:
                gone.update(self._of_record.pop(rid, set()))
            for uid, unit in list(self._by_id.items()):
                if unit.record_id in targets:
                    gone.add(uid)
            if not gone:
                return 0
            affected_users = {self._by_id[u].user_id for u in gone if u in self._by_id}
            for user_id in affected_users:
                index = self._users[user_id]
                for unit_id in gone:
                    unit = index.units.pop(unit_id, None)
                    if unit is None:
                        continue
                    index.lengths.pop(unit_id, None)
                    for term in set(lexical_tokens(unit.text)):
                        posting = index.postings.get(term)
                        if posting is not None:
                            posting.pop(unit_id, None)
                            if not posting:
                                del index.postings[term]
                if index.vectors is not None and index.ids:
                    keep = [n for n, u in enumerate(index.ids) if u not in gone]
                    if len(keep) != len(index.ids):
                        index.vectors = index.vectors[keep] if keep else None
                        index.ids = [index.ids[n] for n in keep]
            for unit_id in gone:
                self._by_id.pop(unit_id, None)
            return len(gone)

    # -- read -------------------------------------------------------------

    def unit(self, unit_id: str) -> RawUnit | None:
        return self._by_id.get(unit_id)

    def _bm25(
        self, user_id: str, text: str, limit: int, allow=None
    ) -> list[tuple[str, float]]:
        index = self._users[user_id]
        terms = tuple(dict.fromkeys(lexical_tokens(text)))
        if not terms or not index.lengths:
            return []
        if allow is None:
            lengths = index.lengths
        else:
            lengths = {
                uid: ln
                for uid, ln in index.lengths.items()
                if (u := index.units.get(uid)) is not None and allow(u)
            }
            if not lengths:
                return []
        n = len(lengths)
        avg = sum(lengths.values()) / n
        scores: dict[str, float] = defaultdict(float)
        for term in terms:
            posting = index.postings.get(term)
            if not posting:
                continue
            df = len(posting) if allow is None else sum(1 for uid in posting if uid in lengths)
            if not df:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for unit_id, tf in posting.items():
                if unit_id not in lengths:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * lengths[unit_id] / avg)
                scores[unit_id] += idf * (tf * (self.k1 + 1.0)) / denom
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]

    def _dense(
        self, user_id: str, text: str, limit: int, allow=None
    ) -> list[tuple[str, float]]:
        index = self._users[user_id]
        if index.vectors is None or not index.ids:
            return []
        if np is None:
            raise RuntimeError("Dense search requires numpy (install mr-mem[aml]).")
        q = np.asarray(self.embedding.embed(text[:DENSE_MAX_CHARS]), dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = index.vectors @ q
        if allow is None:
            order = np.argsort(-scores, kind="stable")[:limit]
            return [(index.ids[int(i)], float(scores[int(i)])) for i in order]
        allowed_idx = [
            i
            for i, uid in enumerate(index.ids)
            if (u := index.units.get(uid)) is not None and allow(u)
        ]
        if not allowed_idx:
            return []
        sub_scores = scores[allowed_idx]
        sub_order = np.argsort(-sub_scores, kind="stable")[:limit]
        return [(index.ids[allowed_idx[int(j)]], float(sub_scores[int(j)])) for j in sub_order]

    def near(self, user_id: str, text: str, share: float) -> list[tuple[RawUnit, float]]:
        """Every unit whose vector score is at least ``share`` of the best one, best first, as
        many as there are (BM25's best when there are no vectors)."""
        with self._lock:
            index = self._users[user_id]
            if index.vectors is None or not index.ids:
                return [(index.units[u], s) for u, s in self._bm25(user_id, text, 1)]
            hits = self._dense(user_id, text, len(index.ids))
            if not hits:
                return []
            floor = share * hits[0][1]
            return [(index.units[u], s) for u, s in hits if s >= floor]

    def search(
        self, user_id: str, text: str, limit: int, *, allow=None
    ) -> list[tuple[RawUnit, float]]:
        with self._lock:
            index = self._users[user_id]
            if allow is not None:
                cand_k = max(limit, self.pool)
                bm25_hits = self._bm25(user_id, text, cand_k, allow=allow)
                if self._fused is None or self.embedding is None:
                    return [(index.units[uid], score) for uid, score in bm25_hits[:limit]]
                dense_hits = self._dense(user_id, text, cand_k, allow=allow)
                rrf: dict[str, float] = defaultdict(float)
                first_seen: dict[str, int] = {}
                for arm_hits in (bm25_hits, dense_hits):
                    for rank, (uid, _) in enumerate(arm_hits, 1):
                        rrf[uid] += 1.0 / (self._fused._rrf_k + rank)
                        first_seen.setdefault(uid, len(first_seen))
                ordered = sorted(rrf, key=lambda uid: (-rrf[uid], first_seen[uid]))[:limit]
                return [(index.units[uid], rrf[uid]) for uid in ordered]
            if self._fused is None:
                hits = self._bm25(user_id, text, limit)
            else:
                fused = self._fused.search(_query(user_id, text, limit))
                hits = [(c.memory_id, float(c.score or 0.0)) for c in fused]
            return [(index.units[uid], score) for uid, score in hits[:limit]]


def _query(user_id: str, text: str, limit: int) -> MemoryRetrievalQuery:
    from mr_mem_aml.source_store import user_scope

    return MemoryRetrievalQuery(scope=user_scope(user_id), text=text, limit=limit)


class _Arm:
    """One retrieval arm with the P1 fixed candidate pool (max(limit, pool))."""

    def __init__(self, owner: RawArm, search) -> None:
        self._owner = owner
        self._search = search

    def search(self, query: MemoryRetrievalQuery) -> tuple[RetrievedMemoryCandidate, ...]:
        if query.limit == 0:
            return ()
        user_id = query.scope.user_id or ""
        hits = self._search(user_id, query.text, max(query.limit, self._owner.pool))
        return tuple(
            RetrievedMemoryCandidate(
                memory_id=uid, provider="raw", provider_ref=f"raw:{uid}", score=score
            )
            for uid, score in hits
        )
