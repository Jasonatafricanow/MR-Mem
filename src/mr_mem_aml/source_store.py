"""AMLSourceStore: the immutable raw source for benchmark runs (ADR-0001 s.10).

AML supplies source material through Add but exposes no host-native session
database during Search, so the adapter keeps raw messages here. Rows are
append-only; a replayed request must match the stored payload exactly.
Canonical Memory refers to these rows only through native ``SourceRef``s.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mr_mem.contracts import Scope, ScopeDomain
from mr_mem.memory.source import SourceRef
from mr_mem_aml.redaction import sanitize_log_text

NAMESPACE = "aml"
# a message no journaled window's [first_seq, last_seq] holds (alias m for messages)
_UNCOVERED = (
    "NOT EXISTS (SELECT 1 FROM windows w WHERE w.user_id=m.user_id "
    "AND w.first_seq<=m.seq AND w.last_seq>=m.seq)"
)
_GENERIC_SPEAKERS = frozenset(
    {"user", "assistant", "system", "ai", "agent", "bot", "model", "human", "person"}
)


def named_speaker(speaker: str | None) -> str:
    """Return a named human participant label, or '' for generic 1:1 role tags."""
    s = str(speaker or "").strip()
    return "" if s.lower() in _GENERIC_SPEAKERS else s


class RequestConflict(ValueError):
    """A request_id was replayed with different content."""


@dataclass(frozen=True, slots=True)
class RawMessage:
    record_id: str
    user_id: str
    session_id: str
    request_id: str
    index: int
    role: str
    content: str
    occurred_at: datetime
    fingerprint: str
    time_given: bool = True  # False: the source gave no time; only the order is real
    speaker: str = ""  # named human participant in multi-person chats; "" for 1:1 user/agent

    @property
    def ref(self) -> SourceRef:
        return SourceRef(
            NAMESPACE,
            self.session_id,
            self.record_id,
            self.occurred_at,
            fingerprint=self.fingerprint,
        )


def user_scope(user_id: str) -> Scope:
    return Scope(ScopeDomain.USER, user_id=user_id)


PAYLOAD_HASH_VERSION = "v2:"


def payload_hash(payload: dict) -> str:
    canonical = {
        "user_id": payload["user_id"],
        "session_id": payload["session_id"],
        "messages": payload["messages"],
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def legacy_payload_hashes(payload: dict, *, raw_messages: list | None = None) -> set[str]:
    """Compatible unversioned hashes for DBs written before v2 speaker normalization."""
    out = {payload_hash(payload)}
    no_speaker = [{k: v for k, v in m.items() if k != "speaker"} for m in payload["messages"]]
    out.add(
        payload_hash(
            {
                "user_id": payload["user_id"],
                "session_id": payload["session_id"],
                "messages": no_speaker,
            }
        )
    )
    if raw_messages is not None and len(raw_messages) == len(no_speaker):
        raw_stripped = []
        for base, raw in zip(no_speaker, raw_messages, strict=True):
            item = dict(base)
            if isinstance(raw, dict) and isinstance(raw.get("speaker"), str):
                spk = raw["speaker"].strip()
                if spk:
                    item["speaker"] = spk
            raw_stripped.append(item)
        out.add(
            payload_hash(
                {
                    "user_id": payload["user_id"],
                    "session_id": payload["session_id"],
                    "messages": raw_stripped,
                }
            )
        )
    return out


class AmlSourceStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA secure_delete=ON")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                received_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'received',
                compiled TEXT,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS messages (
                record_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                seq INTEGER NOT NULL,
                speaker TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS messages_session
                ON messages(user_id, session_id, seq);
            CREATE INDEX IF NOT EXISTS messages_said
                ON messages(user_id, occurred_at);
            CREATE TABLE IF NOT EXISTS windows (
                window_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                first_seq INTEGER NOT NULL,
                last_seq INTEGER NOT NULL,
                compiled TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'compiled'
            );
            CREATE INDEX IF NOT EXISTS windows_range
                ON windows(user_id, first_seq, last_seq);
            CREATE TABLE IF NOT EXISTS threads (
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                window_id TEXT NOT NULL,
                last_seq INTEGER NOT NULL,
                summary TEXT NOT NULL,
                PRIMARY KEY(user_id, thread_id, window_id)
            );
            CREATE TABLE IF NOT EXISTS thread_origins (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                from_thread TEXT NOT NULL,
                from_memory TEXT NOT NULL,
                why TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS thread_members (
                memory_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lineage_questions (
                user_id TEXT NOT NULL,
                question TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                PRIMARY KEY(user_id, question)
            );
            """
        )
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(lineage_questions)")}
        if "last_active" not in columns:  # message time of the latest Block on the line
            self._conn.execute("ALTER TABLE lineage_questions ADD COLUMN last_active TEXT")
            self._conn.execute("UPDATE lineage_questions SET last_active=first_seen")
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(messages)")}
        if "time_given" not in columns:  # 1 = the source gave this message's time
            self._conn.execute("ALTER TABLE messages ADD COLUMN time_given INTEGER")
            # Older stores: a message without source time was stamped receipt
            # time + index microseconds, so it sits within a second of receipt.
            self._conn.execute(
                "UPDATE messages SET time_given = (ABS(julianday(occurred_at) - julianday("
                "(SELECT received_at FROM requests r WHERE r.request_id = messages.request_id)"
                ")) * 86400.0 >= 1.0)"
            )
        if "speaker" not in columns:
            self._conn.execute("ALTER TABLE messages ADD COLUMN speaker TEXT NOT NULL DEFAULT ''")
        else:
            placeholders = ",".join("?" * len(_GENERIC_SPEAKERS))
            self._conn.execute(
                "UPDATE messages SET speaker='' WHERE speaker<>'' AND "
                f"LOWER(TRIM(speaker)) IN ({placeholders})",
                tuple(_GENERIC_SPEAKERS),
            )
        self._conn.commit()
        self._time_given: dict[str, bool] = {}

    def close(self) -> None:
        self._conn.close()

    # -- write --------------------------------------------------------

    def put_request(
        self, payload: dict, *, received_at: datetime, raw_messages: list | None = None
    ) -> str:
        """Store raw messages once. Returns the request status."""
        digest = PAYLOAD_HASH_VERSION + payload_hash(payload)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_hash,status FROM requests WHERE request_id=?",
                (payload["request_id"],),
            ).fetchone()
            if row is not None:
                stored = row[0]
                if stored.startswith(PAYLOAD_HASH_VERSION):
                    matched = stored == digest
                else:
                    matched = stored in legacy_payload_hashes(
                        payload, raw_messages=raw_messages
                    )
                if not matched:
                    raise RequestConflict("request_id replayed with different content")
                return row[1]
            seq = self._conn.execute("SELECT COALESCE(MAX(seq),0) FROM messages").fetchone()[0]
            with self._conn:
                self._conn.execute(
                    "INSERT INTO requests(request_id,user_id,session_id,payload_hash,received_at)"
                    " VALUES (?,?,?,?,?)",
                    (
                        payload["request_id"],
                        payload["user_id"],
                        payload["session_id"],
                        digest,
                        received_at.isoformat(),
                    ),
                )
                for index, message in enumerate(payload["messages"]):
                    occurred = _occurred_at(message.get("timestamp"), received_at, index)
                    content = message["content"]
                    self._conn.execute(
                        "INSERT INTO messages(record_id,user_id,session_id,request_id,idx,"
                        "role,content,occurred_at,fingerprint,seq,time_given,speaker)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            f"{payload['request_id']}:{index}",
                            payload["user_id"],
                            payload["session_id"],
                            payload["request_id"],
                            index,
                            message["role"],
                            content,
                            occurred.isoformat(),
                            hashlib.sha256(content.encode("utf-8")).hexdigest(),
                            seq + index + 1,
                            int(_has_time(message.get("timestamp"))),
                            named_speaker(message.get("speaker")),
                        ),
                    )
            return "received"

    def set_compiled(self, request_id: str, compiled: dict) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE requests SET compiled=?, status='compiled', error=NULL "
                "WHERE request_id=? AND compiled IS NULL",
                (json.dumps(compiled, ensure_ascii=False, sort_keys=True), request_id),
            )

    def set_done(self, request_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE requests SET status='done', error=NULL WHERE request_id=?", (request_id,)
            )

    def set_error(self, request_id: str, error: str) -> None:
        safe = sanitize_log_text(error, limit=2000)
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE requests SET error=? WHERE request_id=?", (safe, request_id)
            )

    def put_window(
        self, window_id: str, user_id: str, first_seq: int, last_seq: int, compiled: dict
    ) -> None:
        """Journal one compile window; the first journal entry wins (replay)."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO windows(window_id,user_id,first_seq,last_seq,compiled)"
                " VALUES (?,?,?,?,?)",
                (
                    window_id,
                    user_id,
                    first_seq,
                    last_seq,
                    json.dumps(compiled, ensure_ascii=False, sort_keys=True),
                ),
            )

    def put_threads(
        self,
        user_id: str,
        window_id: str,
        last_seq: int,
        members: dict[str, str],
        summaries: dict[str, str],
        origins: dict[str, dict] | None = None,
        *, standalone: dict[str, str] | None = None,
    ) -> None:
        """A window's threads (design: a thread is a stretch of a Line): which thread each of its
        SBs
        is in, and each touched thread's summary as it stood after this window, kept beside the
        earlier ones (git-like). Applied again on replay, the first entry wins."""
        with self._lock, self._conn:
            # Detach only the provisional membership. On replay a later assignment may exist.
            self._conn.executemany(
                "DELETE FROM thread_members WHERE user_id=? AND memory_id=? AND thread_id=?",
                [(user_id, m, t) for m, t in (standalone or {}).items()],
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO thread_members(memory_id,user_id,thread_id) VALUES (?,?,?)",
                [(m, user_id, t) for m, t in members.items()],
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO threads(user_id,thread_id,window_id,last_seq,summary) "
                "VALUES (?,?,?,?,?)",
                [(user_id, t, window_id, last_seq, text) for t, text in summaries.items()],
            )
            self._conn.executemany(  # a new thread branches off the step its first SB carries on
                "INSERT OR IGNORE INTO thread_origins(thread_id,user_id,from_thread,"
                "from_memory,why) VALUES (?,?,?,?,?)",
                [
                    (t, user_id, o["thread"], o["step"], o.get("why", ""))
                    for t, o in (origins or {}).items()
                ],
            )

    def visible_records_at(self, user_id: str, cutoff: datetime) -> tuple[set[str], int]:
        """Return (visible_record_ids, max_seq) for ``user_id`` at knowledge cutoff ``cutoff``.

        A message is visible iff its request was received at or before ``cutoff`` (knowledge axis)
        and, when the source supplied a message timestamp (``time_given == 1``), its ``occurred_at``
        is also at or before ``cutoff`` (event axis).
        """
        cutoff_utc = (
            cutoff.astimezone(UTC) if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
        )
        with self._lock:
            rows = self._conn.execute(
                "SELECT m.record_id, m.seq, r.received_at, m.occurred_at, m.time_given "
                "FROM messages m JOIN requests r ON m.request_id = r.request_id "
                "WHERE m.user_id = ?",
                (user_id,),
            ).fetchall()
        visible: set[str] = set()
        max_seq = 0
        for record_id, seq, received_iso, occurred_iso, time_given in rows:
            rec_dt = datetime.fromisoformat(received_iso)
            rec_utc = (
                rec_dt.astimezone(UTC)
                if rec_dt.tzinfo is not None
                else rec_dt.replace(tzinfo=UTC)
            )
            if rec_utc > cutoff_utc:
                continue
            if time_given is None or bool(time_given):
                occ_dt = datetime.fromisoformat(occurred_iso)
                occ_utc = (
                    occ_dt.astimezone(UTC)
                    if occ_dt.tzinfo is not None
                    else occ_dt.replace(tzinfo=UTC)
                )
                if occ_utc > cutoff_utc:
                    continue
            visible.add(record_id)
            seq_int = int(seq)
            if seq_int > max_seq:
                max_seq = seq_int
        return visible, max_seq

    def threads(
        self,
        user_id: str,
        *,
        max_seq: int | None = None,
        allowed_members: set[str] | None = None,
    ) -> dict[str, dict]:
        """thread_id -> {"summary": the latest, "last_seq": its window's last message, "members":
        [...],
        "origin": {"thread", "step", "why"} when it branched off another thread's step}."""
        with self._lock:
            if max_seq is None:
                versions = self._conn.execute(
                    "SELECT thread_id, summary, last_seq FROM threads WHERE user_id=? "
                    "ORDER BY last_seq, rowid",
                    (user_id,),
                ).fetchall()
            else:
                versions = self._conn.execute(
                    "SELECT thread_id, summary, last_seq FROM threads "
                    "WHERE user_id=? AND last_seq<=? ORDER BY last_seq, rowid",
                    (user_id, max_seq),
                ).fetchall()
            members = self._conn.execute(
                "SELECT memory_id, thread_id FROM thread_members WHERE user_id=? ORDER BY rowid",
                (user_id,),
            ).fetchall()
            origins = self._conn.execute(
                "SELECT thread_id, from_thread, from_memory, why FROM thread_origins "
                "WHERE user_id=?",
                (user_id,),
            ).fetchall()
        out: dict[str, dict] = {}
        for t, text, last in versions:
            out.setdefault(t, {"members": []}).update(summary=text, last_seq=last)
        for m, t in members:
            if allowed_members is not None and m not in allowed_members:
                continue
            out.setdefault(t, {"summary": "", "last_seq": 0, "members": []})["members"].append(m)
        for t, frm, step, why in origins:
            if t in out and (allowed_members is None or not step or step in allowed_members):
                out[t]["origin"] = {"thread": frm, "step": step, "why": why}
        return {t: info for t, info in out.items() if info["members"]}

    def window(self, window_id: str) -> tuple[str, dict] | None:
        """(status, compiled) of a journaled window: the first journal entry, which wins."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status, compiled FROM windows WHERE window_id=?", (window_id,)
            ).fetchone()
        return None if row is None else (row[0], json.loads(row[1]))

    def add_to_window(self, window_id: str, key: str, value: object) -> None:
        """Add a later stage's result to a journaled window not yet applied (placement
        "moves": step 2). A key already there wins (replay never pays twice)."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT compiled FROM windows WHERE window_id=? AND status='compiled'", (window_id,)
            ).fetchone()
            if row is None:
                return
            compiled = json.loads(row[0])
            compiled.setdefault(key, value)
            self._conn.execute(
                "UPDATE windows SET compiled=? WHERE window_id=?",
                (json.dumps(compiled, ensure_ascii=False, sort_keys=True), window_id),
            )

    def set_window_done(self, window_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE windows SET status='done' WHERE window_id=?", (window_id,))

    def set_window_deferred(self, window_id: str, reason: str) -> None:
        """A window whose compile was refused or kept failing validation: the cursor moves on
        (it is never picked up by open_window again); `backfill` retries it later."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT compiled FROM windows WHERE window_id=?", (window_id,)
            ).fetchone()
            if row is None:
                return
            compiled = json.loads(row[0])
            compiled["deferred_reason"] = compiled.get("deferred_reason") or sanitize_log_text(
                reason, limit=300
            )
            self._conn.execute(
                "UPDATE windows SET compiled=?, status='deferred' WHERE window_id=?",
                (json.dumps(compiled, ensure_ascii=False, sort_keys=True), window_id),
            )

    def replace_window(self, window_id: str, compiled: dict) -> None:
        """Backfill: a deferred window's journal replaced by a new compile, to be applied."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE windows SET compiled=?, status='compiled' WHERE window_id=?",
                (json.dumps(compiled, ensure_ascii=False, sort_keys=True), window_id),
            )

    def update_window_json(self, window_id: str, compiled: dict) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE windows SET compiled=? WHERE window_id=?",
                (json.dumps(compiled, ensure_ascii=False, sort_keys=True), window_id),
            )

    def deferred_windows(
        self, user_id: str | None = None
    ) -> tuple[tuple[str, str, int, int, dict], ...]:
        """(window_id, user_id, first_seq, last_seq, compiled) of deferred windows, in order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT window_id,user_id,first_seq,last_seq,compiled FROM windows "
                "WHERE status='deferred' AND (? IS NULL OR user_id=?) ORDER BY user_id, first_seq",
                (user_id, user_id),
            ).fetchall()
        return tuple((r[0], r[1], int(r[2]), int(r[3]), json.loads(r[4])) for r in rows)

    def remember_question(self, user_id: str, question: str, at: datetime) -> None:
        """Record that a line was touched at message time ``at``."""
        stamp = at.isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO lineage_questions(user_id,question,first_seen,last_active) "
                "VALUES (?,?,?,?) ON CONFLICT(user_id,question) DO UPDATE SET "
                "last_active=MAX(COALESCE(last_active,''), excluded.last_active)",
                (user_id, question, stamp, stamp),
            )

    # -- read ---------------------------------------------------------

    def compiled(self, request_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT compiled FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
        return None if row is None or row[0] is None else json.loads(row[0])

    def open_window(self, user_id: str) -> tuple[str, int, int, dict] | None:
        """A journaled window not yet applied (a crash between journal and apply)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT window_id,first_seq,last_seq,compiled FROM windows "
                "WHERE user_id=? AND status='compiled' ORDER BY first_seq LIMIT 1",
                (user_id,),
            ).fetchone()
        return None if row is None else (row[0], row[1], row[2], json.loads(row[3]))

    def pending_size(self, user_id: str) -> tuple[int, int]:
        """(characters, messages) of a user's messages no compile window has taken yet."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(LENGTH(content)),0), COUNT(*) FROM messages m "
                f"WHERE m.user_id=? AND {_UNCOVERED}",
                (user_id,),
            ).fetchone()
        return int(row[0]), int(row[1])

    def pending(
        self, user_id: str, within: tuple[int, int] | None = None
    ) -> tuple[tuple[int, RawMessage], ...]:
        """(seq, message) of a user's messages no compile window covers yet ([first_seq,
        last_seq] of each journaled window): with episodes compiled side by side, a later one
        may be journaled before an earlier one, so the highest last_seq is no cursor.
        ``within``: only seqs in that range (one episode)."""
        lo, hi = within or (0, 2**62)
        clause = f"m WHERE m.user_id=? AND m.seq BETWEEN ? AND ? AND {_UNCOVERED} ORDER BY m.seq"
        with self._lock:
            seqs = [
                r[0]
                for r in self._conn.execute(
                    f"SELECT m.seq FROM messages {clause}", (user_id, lo, hi)
                )
            ]
        rows = self._select(clause, (user_id, lo, hi))
        return tuple(zip(seqs, rows, strict=True))

    def seqs_between(self, user_id: str, first_seq: int, last_seq: int) -> tuple[int, ...]:
        with self._lock:
            return tuple(
                r[0]
                for r in self._conn.execute(
                    "SELECT seq FROM messages WHERE user_id=? AND seq BETWEEN ? AND ? ORDER BY seq",
                    (user_id, first_seq, last_seq),
                )
            )

    def last_time(self, user_id: str) -> datetime | None:
        """Message time of the person's latest message: "now" for an offline history."""
        with self._lock:
            row = self._conn.execute(
                "SELECT occurred_at FROM messages WHERE user_id=? ORDER BY seq DESC LIMIT 1",
                (user_id,),
            ).fetchone()
        return None if row is None else datetime.fromisoformat(row[0])

    def places(self, user_id: str) -> dict[str, tuple[int, int]]:
        """record_id -> (session number from 1 in order of first message, seq): where a message
        sits in the person's history, for readouts to show."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_id, session_id, seq FROM messages WHERE user_id=? ORDER BY seq",
                (user_id,),
            ).fetchall()
        sessions: dict[str, int] = {}
        return {r: (sessions.setdefault(s, len(sessions) + 1), q) for r, s, q in rows}

    def session_times(self, user_id: str) -> dict[str, datetime]:
        """record_id -> the time the source gave the latest message before it in its session, for a
        message whose own time the source did not give: when its session had got to. Never the time
        it was stored, nor a time borrowed from a later message or another session."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_id, session_id, occurred_at, time_given FROM messages "
                "WHERE user_id=? ORDER BY seq",
                (user_id,),
            ).fetchall()
        reached: dict[str, datetime] = {}
        out: dict[str, datetime] = {}
        for record, session, at, given in rows:
            if given is None or given:
                reached[session] = datetime.fromisoformat(at)
            elif session in reached:
                out[record] = reached[session]
        return out

    def messages_between(
        self, user_id: str, first_seq: int, last_seq: int
    ) -> tuple[RawMessage, ...]:
        return self._select(
            "WHERE user_id=? AND seq BETWEEN ? AND ? ORDER BY seq", (user_id, first_seq, last_seq)
        )

    def repeated(self, user_id: str, seqs) -> set[int]:
        """Of these seqs, the messages another session already holds (same role, words and given
        time, stored earlier): a forked session's shared start. They are compiled once, where
        they were first stored; the fork goes on from those steps."""
        seqs = list(seqs)
        out: set[int] = set()
        with self._lock:
            for k in range(0, len(seqs), 500):
                part = seqs[k : k + 500]
                out.update(
                    r[0]
                    for r in self._conn.execute(
                        "SELECT m.seq FROM messages m WHERE m.user_id=? AND m.time_given=1 AND "
                        f"m.seq IN ({','.join('?' * len(part))}) AND EXISTS (SELECT 1 FROM "
                        "messages o WHERE o.user_id=m.user_id AND o.session_id<>m.session_id "
                        "AND o.seq<m.seq AND o.occurred_at=m.occurred_at AND o.role=m.role "
                        "AND o.speaker=m.speaker AND o.content=m.content)",
                        [user_id, *part],
                    )
                )
        return out

    def session_keys(self, user_id: str, sessions, before_seq: int) -> set[tuple]:
        """(role, speaker, words, given time) of these sessions' messages before ``before_seq``:
        what a session holds, its repeat of a parent's start included."""
        sessions = list(sessions)
        if not sessions:
            return set()
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, speaker, content, occurred_at, time_given FROM messages "
                f"WHERE user_id=? AND seq<? AND session_id IN ({','.join('?' * len(sessions))})",
                [user_id, before_seq, *sessions],
            ).fetchall()
        return {
            (
                r,
                named_speaker(spk),
                c,
                datetime.fromisoformat(t).isoformat() if g is None or g else None,
            )
            for r, spk, c, t, g in rows
        }

    def seqs_of(self, record_ids) -> list[int]:
        """The seqs of these records (those stored), in no particular order."""
        ids = list(dict.fromkeys(record_ids))
        out: list[int] = []
        with self._lock:
            for k in range(0, len(ids), 500):
                part = ids[k : k + 500]
                placeholders = ",".join("?" * len(part))
                out += [
                    r[0]
                    for r in self._conn.execute(
                        f"SELECT seq FROM messages WHERE record_id IN ({placeholders})",
                        part,
                    )
                ]
        return out

    def window_containing(
        self, user_id: str, first_seq: int, last_seq: int
    ) -> tuple[RawMessage, ...]:
        """The messages of the compile window that holds these seqs (the narrowest journaled
        one covering them), () when none does. For the fork-copy check: a step compiled in a
        window is compared by that window's messages, not by its request's."""
        with self._lock:
            row = self._conn.execute(
                "SELECT first_seq, last_seq FROM windows WHERE user_id=? AND first_seq<=? "
                "AND last_seq>=? ORDER BY last_seq-first_seq LIMIT 1",
                (user_id, first_seq, last_seq),
            ).fetchone()
        if row is None:
            return ()
        return self.messages_between(user_id, row[0], row[1])

    def chars_before(self, user_id: str, seq: int) -> int:
        """Characters of the user's messages stored before ``seq``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(LENGTH(content)),0) FROM messages WHERE user_id=? AND seq<?",
                (user_id, seq),
            ).fetchone()
        return int(row[0])

    def last_compiled_seq(self, user_id: str) -> int:
        """Highest message seq covered by a completed compile window for ``user_id``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(last_seq), 0) FROM windows WHERE user_id=? "
                "AND status IN ('done','deferred')",
                (user_id,),
            ).fetchone()
        return int(row[0]) if row else 0

    def compiled_seq_ranges(self, user_id: str) -> tuple[tuple[int, int], ...]:
        """(first_seq, last_seq) of completed windows that actually ran semantic compilation."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT first_seq, last_seq, compiled FROM windows "
                "WHERE user_id=? AND status IN ('done','deferred') ORDER BY first_seq",
                (user_id,),
            ).fetchall()
        ranges: list[tuple[int, int]] = []
        for first_seq, last_seq, raw_json in rows:
            data = json.loads(raw_json)
            if data.get("raw_only"):
                continue
            if not data.get("blocks") and "assembly" not in data and not data.get("copy"):
                continue
            ranges.append((int(first_seq), int(last_seq)))
        return tuple(ranges)

    def record_meta(self, user_id: str) -> dict[str, tuple[str, str, int]]:
        """record_id -> (role, named_speaker, seq) for fast in-memory filtering during search."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_id, role, speaker, seq FROM messages WHERE user_id=?",
                (user_id,),
            ).fetchall()
        return {r[0]: (r[1], named_speaker(r[2]), int(r[3])) for r in rows}

    def users_with_pending(self) -> tuple[str, ...]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT DISTINCT m.user_id FROM messages m WHERE {_UNCOVERED} "
                "UNION SELECT user_id FROM windows WHERE status='compiled'"
            ).fetchall()
        return tuple(sorted(r[0] for r in rows))

    def users_to_flush(self) -> tuple[str, ...]:
        """Pending windows and users whose last full window left a stretch open."""
        with self._lock:
            opened = self._conn.execute(
                "SELECT DISTINCT m.user_id FROM thread_members m WHERE ("
                "SELECT t.summary FROM threads t WHERE t.user_id=m.user_id "
                "AND t.thread_id=m.thread_id ORDER BY t.last_seq DESC, t.rowid DESC LIMIT 1)=''"
            ).fetchall()
            return tuple(sorted(set(self.users_with_pending()) | {r[0] for r in opened}))

    def request_messages(self, request_id: str) -> tuple[RawMessage, ...]:
        return self._select("WHERE request_id=? ORDER BY idx", (request_id,))

    def context_before(self, message: RawMessage, limit: int) -> tuple[RawMessage, ...]:
        """Earlier messages of the same session, oldest first (context only)."""
        if limit <= 0:
            return ()
        with self._lock:
            seq = self._conn.execute(
                "SELECT seq FROM messages WHERE record_id=?", (message.record_id,)
            ).fetchone()[0]
        rows = self._select(
            "WHERE user_id=? AND session_id=? AND seq<? ORDER BY seq DESC LIMIT ?",
            (message.user_id, message.session_id, seq, limit),
        )
        return tuple(reversed(rows))

    def lines(self, user_id: str) -> tuple[tuple[str, datetime], ...]:
        """Every line of a user with the message time it was last touched."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT question, COALESCE(last_active, first_seen) FROM lineage_questions "
                "WHERE user_id=?",
                (user_id,),
            ).fetchall()
        return tuple((q, datetime.fromisoformat(t)) for q, t in rows)

    def questions(self, user_id: str, limit: int = 50) -> tuple[str, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT question FROM lineage_questions WHERE user_id=? "
                "ORDER BY first_seen DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return tuple(row[0] for row in rows)

    def _select(self, clause: str, args: tuple) -> tuple[RawMessage, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_id,user_id,session_id,request_id,idx,role,content,occurred_at,"
                f"fingerprint,time_given,speaker FROM messages {clause}",
                args,
            ).fetchall()
        return tuple(
            RawMessage(
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                datetime.fromisoformat(r[7]),
                r[8],
                r[9] is None or bool(r[9]),
                named_speaker(r[10]),
            )
            for r in rows
        )

    def all_request_messages(self) -> dict[str, tuple[RawMessage, ...]]:
        """Every stored message grouped by request, each request in message order."""
        grouped: dict[str, list[RawMessage]] = {}
        for message in self._select("ORDER BY seq", ()):
            grouped.setdefault(message.request_id, []).append(message)
        return {rid: tuple(sorted(ms, key=lambda m: m.index)) for rid, ms in grouped.items()}

    def message_by_record(self, record_id: str) -> RawMessage | None:
        found = self._select("WHERE record_id=?", (record_id,))
        return found[0] if found else None

    def message_for(self, ref: SourceRef) -> RawMessage | None:
        if ref.source_namespace != NAMESPACE:
            return None
        return self.message_by_record(ref.record_id)

    # -- SourceRefReader ----------------------------------------------

    def current_ref(self, scope: Scope, ref: SourceRef) -> SourceRef | None:
        message = self.message_for(ref)
        if message is None or scope != user_scope(message.user_id):
            return None
        if message.session_id != ref.session_id:
            return None
        return message.ref

    def time_given(self, record_id: str) -> bool:
        """Did the source give this message's time (else only its order is known)?"""
        known = self._time_given.get(record_id)
        if known is None:
            with self._lock:
                row = self._conn.execute(
                    "SELECT time_given FROM messages WHERE record_id=?", (record_id,)
                ).fetchone()
            known = bool(row and row[0])
            self._time_given[record_id] = known
        return known

    def select_records_for_purge(
        self,
        user_id: str,
        *,
        session_id: str | None = None,
        record_ids: Collection[str] | None = None,
    ) -> set[str]:
        """Return matching record_ids strictly owned by ``user_id``."""
        with self._lock:
            if session_id is None and not record_ids:
                rows = self._conn.execute(
                    "SELECT record_id FROM messages WHERE user_id=?",
                    (user_id,),
                ).fetchall()
                return {str(r[0]) for r in rows}
            if record_ids:
                ids = list(dict.fromkeys(record_ids))
                out: set[str] = set()
                for i in range(0, len(ids), 400):
                    chunk = ids[i : i + 400]
                    placeholders = ",".join("?" * len(chunk))
                    if session_id is not None:
                        rows = self._conn.execute(
                            "SELECT record_id FROM messages WHERE user_id=? AND session_id=? "
                            f"AND record_id IN ({placeholders})",
                            [user_id, session_id, *chunk],
                        ).fetchall()
                    else:
                        rows = self._conn.execute(
                            "SELECT record_id FROM messages WHERE user_id=? "
                            f"AND record_id IN ({placeholders})",
                            [user_id, *chunk],
                        ).fetchall()
                    out.update(str(r[0]) for r in rows)
                return out
            rows = self._conn.execute(
                "SELECT record_id FROM messages WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchall()
            return {str(r[0]) for r in rows}

    def purge(
        self,
        user_id: str,
        *,
        record_ids: Collection[str],
        dead_memory_ids: Collection[str],
        whole_user: bool = False,
    ) -> int:
        """Physically erase messages, empty requests, overlapping windows, and dead threads."""
        recs = list(dict.fromkeys(record_ids))
        dead_mems = list(dict.fromkeys(dead_memory_ids))
        with self._lock:
            deleted_seqs: list[int] = []
            affected_requests: set[str] = set()
            for i in range(0, len(recs), 400):
                chunk = recs[i : i + 400]
                placeholders = ",".join("?" * len(chunk))
                for seq, req_id in self._conn.execute(
                    "SELECT seq, request_id FROM messages WHERE user_id=? "
                    f"AND record_id IN ({placeholders})",
                    [user_id, *chunk],
                ).fetchall():
                    deleted_seqs.append(int(seq))
                    affected_requests.add(str(req_id))
            with self._conn:
                for i in range(0, len(recs), 400):
                    chunk = recs[i : i + 400]
                    placeholders = ",".join("?" * len(chunk))
                    self._conn.execute(
                        f"DELETE FROM messages WHERE user_id=? AND record_id IN ({placeholders})",
                        [user_id, *chunk],
                    )
                if whole_user:
                    self._conn.execute("DELETE FROM messages WHERE user_id=?", (user_id,))
                    self._conn.execute("DELETE FROM requests WHERE user_id=?", (user_id,))
                    self._conn.execute("DELETE FROM windows WHERE user_id=?", (user_id,))
                    self._conn.execute("DELETE FROM thread_members WHERE user_id=?", (user_id,))
                    self._conn.execute("DELETE FROM threads WHERE user_id=?", (user_id,))
                    self._conn.execute("DELETE FROM thread_origins WHERE user_id=?", (user_id,))
                    self._conn.execute(
                        "DELETE FROM lineage_questions WHERE user_id=?", (user_id,)
                    )
                else:
                    if affected_requests:
                        req_list = list(affected_requests)
                        for i in range(0, len(req_list), 400):
                            chunk = req_list[i : i + 400]
                            placeholders = ",".join("?" * len(chunk))
                            self._conn.execute(
                                "DELETE FROM requests WHERE user_id=? "
                                f"AND request_id IN ({placeholders}) "
                                "AND NOT EXISTS (SELECT 1 FROM messages m "
                                "WHERE m.request_id = requests.request_id)",
                                [user_id, *chunk],
                            )
                    for seq in deleted_seqs:
                        self._conn.execute(
                            "DELETE FROM windows WHERE user_id=? "
                            "AND first_seq<=? AND last_seq>=?",
                            (user_id, seq, seq),
                        )
                    for i in range(0, len(dead_mems), 400):
                        chunk = dead_mems[i : i + 400]
                        placeholders = ",".join("?" * len(chunk))
                        self._conn.execute(
                            "DELETE FROM thread_members WHERE user_id=? "
                            f"AND memory_id IN ({placeholders})",
                            [user_id, *chunk],
                        )
                    self._conn.execute(
                        "DELETE FROM threads WHERE user_id=? AND thread_id NOT IN "
                        "(SELECT DISTINCT thread_id FROM thread_members WHERE user_id=?)",
                        (user_id, user_id),
                    )
                    self._conn.execute(
                        "DELETE FROM thread_origins WHERE user_id=? AND thread_id NOT IN "
                        "(SELECT DISTINCT thread_id FROM thread_members WHERE user_id=?)",
                        (user_id, user_id),
                    )
                    for i in range(0, len(dead_mems), 400):
                        chunk = dead_mems[i : i + 400]
                        placeholders = ",".join("?" * len(chunk))
                        self._conn.execute(
                            "DELETE FROM thread_origins WHERE user_id=? "
                            f"AND from_memory IN ({placeholders})",
                            [user_id, *chunk],
                        )
            for rid in recs:
                self._time_given.pop(rid, None)
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return len(deleted_seqs)

    def render(self, ref: SourceRef) -> str | None:
        message = self.message_for(ref)
        if message is None:
            return None
        who = message.speaker or message.role
        if not self.time_given(message.record_id):
            return f"[Original message] {who}: {message.content}"
        stamp = message.occurred_at.strftime("%Y-%m-%d %H:%M")
        return f"[Original message | {stamp}] {who}: {message.content}"


def _has_time(timestamp: object) -> bool:
    return isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool)


def _occurred_at(timestamp: object, received_at: datetime, index: int) -> datetime:
    if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
        return datetime.fromtimestamp(timestamp / 1000.0, tz=UTC)
    # No source time: keep arrival order deterministic within the request.
    return received_at + timedelta(microseconds=index)
