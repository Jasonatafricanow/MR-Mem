"""Explicit vectors only: Qdrant owns derived points, never canonical Memory."""

import json
import logging
import threading
from collections.abc import Collection
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from mr_mem.memory.contracts import CommittedMemory
from mr_mem.memory.embedding import (
    EmbeddingProvider,
    projection_target,
    validate_vector,
)
from mr_mem.memory.projection import ProjectionIntent, ProjectionQueue
from mr_mem.memory.providers.errors import (
    ProviderPackageMissing,
    ProviderStorageUnavailable,
)
from mr_mem.memory.retrieval import (
    MemoryRetrievalQuery,
    RetrievalProviderUnavailable,
    RetrievedMemoryCandidate,
)
from mr_mem.memory.store import CanonicalMemoryStore, scope_json

log = logging.getLogger(__name__)


class QdrantIndex:
    """One explicitly opened client, shared by separate read/write capabilities."""

    collection = "memory"
    logic_collection = "memory_logic"

    def __init__(
        self,
        client: Any,
        models: Any,
        embedding: EmbeddingProvider,
        namespace: str,
        canonical_path: Path,
    ):
        self._client, self._models, self._embedding = client, models, embedding
        self.identity = embedding.identity
        self.target = projection_target(self.identity)
        self._namespace = namespace
        self._canonical_path = canonical_path.resolve()
        self._metadata = {
            "mr_namespace": namespace,
            "mr_target": self.target,
            "mr_embedding": asdict(self.identity),
            "mr_schema": "qdrant-cosine-v1",
        }
        self._logic_metadata = {
            "mr_namespace": namespace,
            "mr_target": f"{self.target}:logic",
            "mr_embedding": asdict(self.identity),
            "mr_schema": "qdrant-cosine-logic-v1",
        }
        # scope -> rows of Qdrant's local collection: its local mode scores every point of every
        # scope and filters the payloads in Python, so a query took ~2 s at 150k points (AML Full,
        # 2026-11-01) and 16 queued Searches ran past a gateway's 20 s; a filtered scroll is worse
        # (every page sorts all ids). One pass over the payloads groups the rows; a search scores
        # its scope's rows only: the same exact cosine ranking. None: not grouped yet
        self._rows: dict[str, list[int]] | None = None
        self._logic_rows: dict[str, list[int]] | None = None
        self._rows_lock = threading.Lock()
        self._pending_logic: dict[str, CommittedMemory] = {}

    def _local(self) -> Any:
        """Qdrant's local-mode collection (qdrant-client 1.19 internals); raises when remote."""
        return self._client._client.collections[self.collection]

    def _scope_rows(self, scope: str) -> list[int]:
        with self._rows_lock:
            if self._rows is None:
                rows: dict[str, list[int]] = {}
                for n, payload in enumerate(self._local().payload):
                    if (
                        payload.get("mr_namespace") == self._namespace
                        and payload.get("mr_target") == self.target
                    ):
                        rows.setdefault(payload.get("mr_scope"), []).append(n)
                self._rows = rows
            return list(self._rows.get(scope, ()))

    def _scope_upserted(self, scope: str, point_id: str) -> None:
        with self._rows_lock:
            if self._rows is None:
                return  # grouped whole when first searched
            n = self._local().ids.get(point_id)
            rows = self._rows.setdefault(scope, [])
            if n is not None and n not in rows:
                rows.append(n)

    def _check(self) -> None:
        if self._embedding.identity != self.identity:
            raise ProviderStorageUnavailable("embedding identity changed on an open index")
        try:
            config = self._client.get_collection(self.collection).config
            if (
                config.metadata != self._metadata
                or config.params.vectors.size != self.identity.dimension
                or config.params.vectors.distance != self._models.Distance.COSINE
            ):
                raise ProviderStorageUnavailable("incompatible semantic index identity/geometry")
        except ProviderStorageUnavailable:
            raise
        except Exception as exc:
            raise ProviderStorageUnavailable("semantic index missing or unavailable") from exc

    def _create(self) -> None:
        self._client.create_collection(
            self.collection,
            vectors_config=self._models.VectorParams(
                size=self.identity.dimension,
                distance=self._models.Distance.COSINE,
            ),
            metadata=self._metadata,
        )

    def point_id(self, memory_id: str) -> str:
        """Derived upsert key; canonical identity is always retained separately."""
        key = json.dumps(["mr-point-v1", self._namespace, self.target, memory_id])
        return str(uuid5(NAMESPACE_URL, key))

    def logic_point_id(self, memory_id: str) -> str:
        """Derived upsert key for the de-topicalized underlying-logic subspace."""
        key = json.dumps(["mr-logic-point-v1", self._namespace, self.target, memory_id])
        return str(uuid5(NAMESPACE_URL, key))

    def _ensure_logic_collection(self) -> None:
        if not self._client.collection_exists(self.logic_collection):
            self._client.create_collection(
                self.logic_collection,
                vectors_config=self._models.VectorParams(
                    size=self.identity.dimension,
                    distance=self._models.Distance.COSINE,
                ),
                metadata=self._logic_metadata,
            )

    def _logic_local(self) -> Any:
        return self._client._client.collections[self.logic_collection]

    def _logic_scope_rows(self, scope: str) -> list[int]:
        with self._rows_lock:
            if self._logic_rows is None:
                rows: dict[str, list[int]] = {}
                for n, payload in enumerate(self._logic_local().payload):
                    if (
                        payload.get("mr_namespace") == self._namespace
                        and payload.get("mr_target") == f"{self.target}:logic"
                    ):
                        rows.setdefault(payload.get("mr_scope"), []).append(n)
                self._logic_rows = rows
            return list(self._logic_rows.get(scope, ()))

    def _logic_scope_upserted(self, scope: str, point_id: str) -> None:
        with self._rows_lock:
            if self._logic_rows is None:
                return
            try:
                n = self._logic_local().ids.get(point_id)
            except AttributeError:
                return
            rows = self._logic_rows.setdefault(scope, [])
            if n is not None and n not in rows:
                rows.append(n)

    def upsert_logic(self, memory: CommittedMemory) -> bool:
        """Best-effort upsert of optional V_logic, isolated from primary canonical/matter writes."""
        attrs = dict(memory.attributes)
        logic_text = str(attrs.get("logic") or "").strip()
        if not logic_text:
            self._pending_logic.pop(memory.memory_id, None)
            return True
        scope = scope_json(memory.scope)
        try:
            self._ensure_logic_collection()
            logic_vec = validate_vector(self._embedding.embed(logic_text), self.identity)
            logic_pid = self.logic_point_id(memory.memory_id)
            logic_payload = self._logic_metadata | {
                "mr_memory_id": memory.memory_id,
                "mr_scope": scope,
                "mr_logic": logic_text,
                "mr_holder": str(attrs.get("holder") or ""),
                "mr_stance": str(attrs.get("stance") or ""),
            }
            self._client.upsert(
                self.logic_collection,
                points=[
                    self._models.PointStruct(
                        id=logic_pid,
                        vector=list(logic_vec),
                        payload=logic_payload,
                    )
                ],
                wait=True,
            )
            self._logic_scope_upserted(scope, logic_pid)
        except Exception as exc:  # noqa: BLE001 - optional subspace never blocks primary writes
            self._pending_logic[memory.memory_id] = memory
            log.warning(
                "optional V_logic upsert deferred for %s: %s", memory.memory_id, str(exc)[:200]
            )
            return False
        self._pending_logic.pop(memory.memory_id, None)
        return True

    def retry_pending_logic(self, scope: Any = None) -> int:
        """Retry deferred optional V_logic upserts (filtered to ``scope`` when given)."""
        if not self._pending_logic:
            return 0
        target_scope = None if scope is None else scope_json(scope)
        recovered = 0
        for mem in list(self._pending_logic.values()):
            if target_scope is not None and scope_json(mem.scope) != target_scope:
                continue
            if self.upsert_logic(mem):
                recovered += 1
        return recovered

    def logic_vectors_for_scope(self, scope: Any) -> dict[str, tuple[float, ...]]:
        """Return stored underlying-logic vectors (memory_id -> V_logic) for one scope."""
        self.retry_pending_logic(scope)
        if not self._client.collection_exists(self.logic_collection):
            return {}
        target_scope = scope_json(scope)
        try:
            local = self._logic_local()
        except AttributeError:
            local = None
        if local is not None:
            (name,) = local.vectors
            rows = self._logic_scope_rows(target_scope)
            deleted = local.deleted
            out: dict[str, tuple[float, ...]] = {}
            for n in rows:
                if deleted[n]:
                    continue
                payload = local.payload[n]
                mid = payload.get("mr_memory_id")
                if (
                    isinstance(mid, str)
                    and mid.strip()
                    and all(payload.get(k) == v for k, v in self._logic_metadata.items())
                    and payload.get("mr_scope") == target_scope
                ):
                    out[mid] = tuple(float(x) for x in local.vectors[name][n])
            return out
        filters = self._logic_metadata | {"mr_scope": target_scope}
        qfilter = self._models.Filter(
            must=[
                self._models.FieldCondition(
                    key=key, match=self._models.MatchValue(value=value)
                )
                for key, value in filters.items()
            ]
        )
        out = {}
        offset = None
        while True:
            pts, offset = self._client.scroll(
                self.logic_collection,
                scroll_filter=qfilter,
                limit=256,
                offset=offset,
                with_vectors=True,
                with_payload=True,
            )
            for pt in pts:
                mid = (pt.payload or {}).get("mr_memory_id")
                if isinstance(mid, str) and mid.strip() and pt.vector is not None:
                    out[mid] = tuple(float(x) for x in pt.vector)
            if offset is None:
                break
        return out

    def search_logic(self, query: MemoryRetrievalQuery) -> tuple[RetrievedMemoryCandidate, ...]:
        """Search the underlying-logic subspace (`memory_logic`) for structural matches."""
        self.retry_pending_logic(query.scope)
        if query.limit == 0 or not self._client.collection_exists(self.logic_collection):
            return ()
        vector = validate_vector(self._embedding.embed(query.text), self.identity)
        scope = scope_json(query.scope)
        try:
            import numpy as np

            local = self._logic_local()
            (name,) = local.vectors
            rows = np.asarray(self._logic_scope_rows(scope), dtype=np.int64)
            if rows.size:
                rows = rows[np.asarray(local.deleted)[rows] == 0]
            if not rows.size:
                return ()
            q = np.asarray(vector, dtype=np.float32)
            q /= max(float(np.linalg.norm(q)), 1e-12)
            matrix = np.asarray(local.vectors[name][rows], dtype=np.float32)
            scores = (matrix @ q) / np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
            result = []
            for i in np.argsort(-scores, kind="stable"):
                if len(result) == query.limit:
                    break
                n = int(rows[i])
                payload, point = local.payload[n], local.ids_inv[n]
                mid = payload.get("mr_memory_id")
                if (
                    isinstance(mid, str)
                    and mid.strip()
                    and all(payload.get(k) == v for k, v in self._logic_metadata.items())
                    and payload.get("mr_scope") == scope
                    and str(point) == self.logic_point_id(mid)
                ):
                    result.append(
                        RetrievedMemoryCandidate(
                            mid, "qdrant_logic", provider_ref=str(point), score=float(scores[i])
                        )
                    )
            return tuple(result)
        except Exception:  # noqa: BLE001 - fall back to Qdrant API query
            pass
        filters = {
            "mr_namespace": self._namespace,
            "mr_target": f"{self.target}:logic",
            "mr_scope": scope,
        }
        raw = self._client.query_points(
            self.logic_collection,
            query=list(vector),
            limit=query.limit,
            with_vectors=False,
            query_filter=self._models.Filter(
                must=[
                    self._models.FieldCondition(
                        key=key,
                        match=self._models.MatchValue(value=value),
                    )
                    for key, value in filters.items()
                ]
            ),
        ).points
        return tuple(
            RetrievedMemoryCandidate(
                mid, "qdrant_logic", provider_ref=str(hit.id), score=float(hit.score)
            )
            for hit in raw[: query.limit]
            if isinstance(hit.payload, dict)
            and isinstance((mid := hit.payload.get("mr_memory_id")), str)
            and mid.strip()
        )

    def writer(self) -> "QdrantProjectionWriter":
        return QdrantProjectionWriter(self)

    def retrieval(self) -> "QdrantRetrievalProvider":
        return QdrantRetrievalProvider(self)

    def vectors_for_scope(self, scope: Any) -> dict[str, tuple[float, ...]]:
        """Return stored vectors (memory_id -> vector) for one scope without re-embedding."""
        if not self._client.collection_exists(self.collection):
            return {}
        target_scope = scope_json(scope)
        try:
            local = self._local()
        except AttributeError:
            local = None
        if local is not None:
            (name,) = local.vectors
            rows = self._scope_rows(target_scope)
            deleted = local.deleted
            out: dict[str, tuple[float, ...]] = {}
            for n in rows:
                if deleted[n]:
                    continue
                payload = local.payload[n]
                mid = payload.get("mr_memory_id")
                if (
                    isinstance(mid, str)
                    and mid.strip()
                    and all(payload.get(k) == v for k, v in self._metadata.items())
                    and payload.get("mr_scope") == target_scope
                ):
                    out[mid] = tuple(float(x) for x in local.vectors[name][n])
            return out

        filters = self._metadata | {"mr_scope": target_scope}
        qfilter = self._models.Filter(
            must=[
                self._models.FieldCondition(
                    key=key, match=self._models.MatchValue(value=value)
                )
                for key, value in filters.items()
            ]
        )
        out = {}
        offset = None
        while True:
            pts, offset = self._client.scroll(
                self.collection,
                scroll_filter=qfilter,
                limit=256,
                offset=offset,
                with_vectors=True,
                with_payload=True,
            )
            for pt in pts:
                mid = (pt.payload or {}).get("mr_memory_id")
                if isinstance(mid, str) and mid.strip() and pt.vector is not None:
                    out[mid] = tuple(float(x) for x in pt.vector)
            if offset is None:
                break
        return out

    def delete_memories(self, scope: Any, memory_ids: Collection[str]) -> int:
        """Physically delete points for ``memory_ids`` from ``memory`` and ``memory_logic``."""
        del scope
        ids = [mid for mid in dict.fromkeys(memory_ids) if isinstance(mid, str) and mid.strip()]
        if not ids:
            return 0
        point_ids = [self.point_id(mid) for mid in ids]
        logic_point_ids = [self.logic_point_id(mid) for mid in ids]
        if self._client.collection_exists(self.collection):
            self._client.delete(
                self.collection,
                points_selector=self._models.PointIdsList(points=point_ids),
                wait=True,
            )
        if self._client.collection_exists(self.logic_collection):
            self._client.delete(
                self.logic_collection,
                points_selector=self._models.PointIdsList(points=logic_point_ids),
                wait=True,
            )
        for mid in ids:
            self._pending_logic.pop(mid, None)
        with self._rows_lock:
            self._rows = None
            self._logic_rows = None
        return len(ids)

    def close(self) -> None:
        self._client.close()

    def wipe(self) -> None:
        """Explicitly remove this derived collection only."""
        if self._client.collection_exists(self.collection):
            self._check()
            self._client.delete(
                self.collection,
                points_selector=self._models.FilterSelector(
                    filter=self._models.Filter(),
                ),
                wait=True,
            )
            if self._client.count(self.collection, exact=True).count != 0:
                raise ProviderStorageUnavailable("semantic index wipe incomplete")
            self._client.delete_collection(self.collection)
        if self._client.collection_exists(self.logic_collection):
            self._client.delete_collection(self.logic_collection)
        with self._rows_lock:
            self._rows = None
            self._logic_rows = None

    def rebuild(self, queue: ProjectionQueue) -> int:
        """Explicit destructive index rebuild; canonical rows are only read."""
        self.writer().validate_queue(queue)
        count = queue.rebuild(target=self.target, reset=True)
        self.wipe()
        self._create()
        return count


class QdrantProjectionWriter:
    def __init__(self, index: QdrantIndex):
        self._index = index

    def validate_queue(self, queue: ProjectionQueue) -> None:
        if queue.database_path != self._index._canonical_path:
            raise ValueError("projection queue belongs to a different Runtime database")

    def upsert(self, memory: CommittedMemory, *, intent: ProjectionIntent) -> str:
        index = self._index
        if (
            intent.target != index.target
            or intent.memory_id != memory.memory_id
            or intent.operation != "upsert"
        ):
            raise ValueError("projection intent does not match configured target/Memory")
        canonical = CanonicalMemoryStore(index._canonical_path, read_only=True)
        try:
            if canonical.get(memory.memory_id) != memory:
                raise ValueError("Memory is not canonical in the configured Runtime")
        finally:
            canonical.close()
        if not index._client.collection_exists(index.collection):
            index._create()
        index._check()
        attrs = dict(memory.attributes)
        matter_text = str(attrs.get("matter") or "").strip()
        embed_text = matter_text if matter_text else memory.content
        vector = validate_vector(index._embedding.embed(embed_text), index.identity)
        point_id = index.point_id(memory.memory_id)
        scope = scope_json(memory.scope)
        payload = index._metadata | {
            "mr_memory_id": memory.memory_id,
            "mr_scope": scope,
        }
        try:
            index._client.upsert(
                index.collection,
                points=[
                    index._models.PointStruct(
                        id=point_id,
                        vector=list(vector),
                        payload=payload,
                    )
                ],
                wait=True,
            )
        except Exception as exc:
            raise RetrievalProviderUnavailable("Qdrant projection failed") from exc
        index._scope_upserted(scope, point_id)
        index.upsert_logic(memory)
        return point_id


class QdrantRetrievalProvider:
    """Read capability: no admission, persistence, wipe or rebuild methods."""

    def __init__(self, index: QdrantIndex):
        self._index = index

    def search(self, query: MemoryRetrievalQuery) -> tuple[RetrievedMemoryCandidate, ...]:
        if query.limit == 0:
            return ()
        index = self._index
        index._check()
        try:
            vector = validate_vector(index._embedding.embed(query.text), index.identity)
        except Exception as exc:
            raise RetrievalProviderUnavailable("Qdrant semantic query failed") from exc
        try:
            return self._scoped(query, vector)
        except Exception:  # noqa: BLE001 - Qdrant's own query below gives the same ranking
            pass
        try:
            filters = {
                "mr_namespace": index._namespace,
                "mr_target": index.target,
                "mr_scope": scope_json(query.scope),
            }
            raw = index._client.query_points(
                index.collection,
                query=list(vector),
                limit=query.limit,
                with_vectors=False,
                query_filter=index._models.Filter(
                    must=[
                        index._models.FieldCondition(
                            key=key,
                            match=index._models.MatchValue(value=value),
                        )
                        for key, value in filters.items()
                    ]
                ),
            ).points
        except Exception as exc:
            raise RetrievalProviderUnavailable("Qdrant semantic query failed") from exc
        result = []
        for hit in raw[: query.limit]:
            payload = hit.payload
            if not isinstance(payload, dict):
                continue
            memory_id = payload.get("mr_memory_id")
            if (
                not isinstance(memory_id, str)
                or not memory_id.strip()
                or any(payload.get(k) != v for k, v in index._metadata.items())
                or payload.get("mr_scope") != scope_json(query.scope)
                or str(hit.id) != index.point_id(memory_id)
            ):
                continue
            try:
                result.append(
                    RetrievedMemoryCandidate(
                        memory_id,
                        "qdrant",
                        provider_ref=str(hit.id),
                        score=float(hit.score),
                    )
                )
            except (ValueError, TypeError):
                continue
        return tuple(result)

    def _scoped(self, query: MemoryRetrievalQuery, vector) -> tuple[RetrievedMemoryCandidate, ...]:
        import numpy as np

        index = self._index
        scope = scope_json(query.scope)
        local = index._local()
        (name,) = local.vectors
        rows = np.asarray(index._scope_rows(scope), dtype=np.int64)
        if rows.size:
            rows = rows[np.asarray(local.deleted)[rows] == 0]  # 0/1 flags, not bools
        if not rows.size:
            return ()
        q = np.asarray(vector, dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        matrix = np.asarray(local.vectors[name][rows], dtype=np.float32)
        scores = (matrix @ q) / np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
        result = []
        for i in np.argsort(-scores, kind="stable"):
            if len(result) == query.limit:
                break
            n = int(rows[i])
            payload, point = local.payload[n], local.ids_inv[n]
            memory_id = payload.get("mr_memory_id")
            if (
                isinstance(memory_id, str)
                and memory_id.strip()
                and all(payload.get(k) == v for k, v in index._metadata.items())
                and payload.get("mr_scope") == scope
                and str(point) == index.point_id(memory_id)
            ):
                result.append(
                    RetrievedMemoryCandidate(
                        memory_id, "qdrant", provider_ref=str(point), score=float(scores[i])
                    )
                )
        return tuple(result)


def open_qdrant_index(
    *,
    index_root: Path | str,
    canonical_path: Path | str,
    namespace: str,
    embedding: EmbeddingProvider,
    create: bool = False,
) -> QdrantIndex:
    """Open a standalone derived Qdrant index for one MR-Mem namespace."""
    if type(create) is not bool:
        raise ValueError("create must be bool")
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("namespace must be nonempty")
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise ProviderPackageMissing("install mr-mem[vector] for Qdrant") from exc

    canonical = Path(canonical_path).resolve()
    root = Path(index_root).resolve()
    path = root / "qdrant" / projection_target(embedding.identity)
    if not create and not (path / "meta.json").is_file():
        raise ProviderStorageUnavailable("configured Qdrant index is absent")

    client = None
    try:
        client = QdrantClient(path=str(path))
        index = QdrantIndex(client, models, embedding, namespace, canonical)
        if create and not client.collection_exists(index.collection):
            index._create()
        index._check()
        return index
    except Exception as exc:
        if client is not None:
            client.close()
        if isinstance(exc, RetrievalProviderUnavailable):
            raise
        raise ProviderStorageUnavailable("cannot open configured Qdrant index") from exc
