"""Runtime configuration (JSON file). Fields: docs/AML.md; full configs: examples/."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mr_mem.contracts.compile_profile import (
    PROFILE_POLICIES,
    parse_compile_profile,
    resolve_scope_compile_profile,
)
from mr_mem.integrations.path_a_read import ReadPolicy

POLICY_PROFILES = ("aml_benchmark", "production_assistant")


def tenant_data_dir(root: Path | str, user_id: str) -> Path:
    """Deterministic, traversal-safe per-user data directory under ``root / 'tenants'``."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a nonempty string")
    cleaned = "".join(
        ch for ch in user_id if ch.isascii() and (ch.isalnum() or ch in ("_", "-"))
    )[:24]
    slug = cleaned or "u"
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
    tenants_root = Path(root) / "tenants"
    target = tenants_root / f"{slug}_{digest}"
    if target.resolve().parent != tenants_root.resolve():
        raise ValueError("invalid tenant path")
    return target


@dataclass(frozen=True)
class RuntimeConfig:
    data_dir: Path
    compiler: dict[str, Any]
    search_mode: str = "path_a"  # path_a | baseline
    policy_profile: str = "aml_benchmark"  # aml_benchmark | production_assistant
    context_messages: int = 20
    # the person's offset from UTC in minutes (480: Beijing). The message times the compiler
    # reads, the stretch layer's time ranges and the dates the terminator compares are the
    # person's clock, and the readout shows the same unless line_read sets its own: "this
    # evening" said at 20:02 Beijing was read at 12:02 UTC and written as the day before
    tz_minutes: int = 0
    embedding: dict[str, Any] | None = None
    hyde: str = "off"  # off | fallback | augmented
    # the completion backend HyDE writes its hypothetical passage with; None: the compiler's
    hyde_backend: dict | None = None
    read_policy: ReadPolicy = field(default_factory=ReadPolicy)
    host: str = "127.0.0.1"
    port: int = 8765
    auth_token_env: str | None = None
    admin_token_env: str | None = None
    scoped_tokens_env: str | None = None
    privacy: dict[str, Any] | None = None
    tenant_isolation: str = "shared"  # shared | per_user
    compile_concurrency: int = 4  # parallel model calls across different user_ids
    # Search reads on top of raw-message retrieval (the P1 baseline protocol,
    # raw_arm.py); off = the older Block-retrieval base list.
    raw_base: bool = False
    # >0: a message longer than this many characters is indexed by its paragraphs (consecutive
    # ones joined up to RAW_PART_CHARS), so a hit is the part that matched, not the whole message
    raw_split: int = 0
    # design 5.5 (user 11-13): a compiled message is indexed by the pieces its SBs point to;
    # a hit piece brings its SB by lookup, and the readout follows the message's nature
    raw_pieces: bool = False
    append_options: bool = True  # multiple-choice options appended to the query (P1)
    # A request the compiler endpoint permanently rejects (HTTP 4xx, e.g. content
    # moderation) keeps its raw evidence but yields no Blocks instead of failing Add.
    skip_rejected_compiles: bool = False
    # Any compile that still fails after its retries keeps its raw evidence (searchable as P1 is)
    # and
    # yields no Blocks, so Add answers 200 as the AML contract requires; counted, never silent.
    keep_raw_on_compile_failure: bool = False
    # Non-transport compile failures (content refusal or exhausted format retries) are marked
    # 'deferred' in windows so the cursor moves on without head-of-line blocking, and can be
    # retried later via `mr-mem-aml backfill`.
    defer_failed_windows: bool = True
    # Search first compiles what is left of that user's history (the tail window an Add has not
    # closed);
    # AML never calls flush, and Search may run 30 minutes.
    compile_before_search: bool = False
    # Compile in windows of our own, not per Add (design 4.7): {"soft": n, "hard": n,
    # "measure": "messages" | "chars", "gap_minutes": a pause that ends a stretch,
    # "max_messages", "max_chars_per_user"}; "chars" counts the text, as message lengths
    # differ a hundredfold. Add stores raw text at once; a window closes at the first natural
    # breakpoint after "soft", where an SB is complete (session change, long pause, and the
    # turn boundary of the scene), at "hard" at the latest; flush compiles what is left.
    compile_window: dict[str, int | str] = field(
        default_factory=lambda: {"soft": 40000, "hard": 80000, "measure": "chars"}
    )
    # Conversation scene (design 4.1, 4.7): "chat" = the interaction is the content,
    # a turn ends when the person speaks again after the assistant; "work" = a block
    # is the assistant's report and the person's feedback on it, so a turn ends when
    # the assistant speaks again after the person.
    scene: str = "chat"
    # search in path_a mode reads by the upward index (line_read.py, design 5.3, 5.5): raw hits ->
    # their SBs -> the Line around them, plus raw snippets; None: the PathAReader read, which
    # gives raw hits and SBs without the Lines.
    # Keys of line_read.LineReadPolicy (sbs, up, down, raw_k, sb_k, rrf_k, tz_minutes, raw_full)
    line_read: dict[str, int] | None = None
    # windows compiled in the background, not inside Add: {"search_wait": seconds a Search waits
    # for the user's compiling to go idle before it answers with what is there (15), "idle_tail":
    # seconds without an Add before the tail window is compiled too (30), "search_closes_tail":
    # false: a Search only waits for the compiling under way, it does not compile the tail}. For a
    # gateway that
    # cuts requests short (InstaBox: about 20 seconds); None: Add compiles, Search flushes first
    background_compile: dict[str, float] | None = None
    # what step 1 reads ({"assistant_head": n}: each assistant message to n characters, a code
    # block in it to its first 200; search and readout keep the raw text whole). Evaluation
    # ingests whole histories at once, where nothing is cached: compile cost is every token read
    # {"blocks": true}: step 1 says which paragraphs of a message an SB comes from, as character
    # spans of the raw text (docs/LCE_DESIGN.md 5.5); assistant_head then cuts each paragraph, not
    # the message, so that the numbers hold
    compile_input: dict[str, int] | None = None
    # Search, path_a with line_read: a decision model judges the question over its raw hits and may
    # put one note in front (decision.py: the person's own contradicting statements, or a detail
    # the person never stated). {"base_url" | "base_url_env", "api_key_env", "model", "timeout",
    # "workers", "hits"}; None: off
    decision: dict[str, Any] | None = None
    # Compile profile routing ("work" | "companion" | "legacy" | None -> legacy fallback).
    # When resolved to "work" or "companion", raw_base=True is automatically guaranteed as the
    # raw sub-span hybrid retrieval safety net.
    compile_profile: str | None = None
    # Optional per-scope / per-user_id compile profile map supporting exact keys or "prefix*"
    # globs (e.g. {"work:*": "work", "coding:*": "work", "companion:*": "companion"}).
    scope_compile_profiles: dict[str, str] | None = None
    # Engine mode: "truespan_v41" (default; SQLiteTrueSpanRepository + DynamicSessionRuntime
    # exposing /v1/memory/*). "legacy" is still accepted for backwards-compatible JSON configs.
    engine_mode: str = "truespan_v41"
    # Optional SQLite WAL path for TrueSpan stores.
    sqlite_path: str | None = None

    def __post_init__(self) -> None:
        if type(self.tz_minutes) is not int or not -840 <= self.tz_minutes <= 840:
            raise ValueError("tz_minutes must be an integer in [-840, 840]")
        if self.scene not in ("chat", "work"):
            raise ValueError("scene must be 'chat' or 'work'")
        if self.engine_mode not in ("legacy", "truespan_v41"):
            raise ValueError(
                f"engine_mode must be 'legacy' or 'truespan_v41', got {self.engine_mode!r}"
            )
        if self.compile_profile is not None:
            parse_compile_profile(self.compile_profile)
        if self.scope_compile_profiles is not None:
            if not isinstance(self.scope_compile_profiles, dict):
                raise ValueError("scope_compile_profiles must be a JSON object")
            for scope_key, mapped_prof in self.scope_compile_profiles.items():
                if not isinstance(scope_key, str) or not scope_key.strip():
                    raise ValueError("scope_compile_profiles keys must be nonempty strings")
                parse_compile_profile(mapped_prof)
        resolved_default = resolve_scope_compile_profile(
            store_default=self.compile_profile,
            scene_fallback=self.scene,
        )
        needs_raw_base = resolved_default.force_raw_base_fallback or any(
            PROFILE_POLICIES[parse_compile_profile(v)].force_raw_base_fallback
            for v in (self.scope_compile_profiles or {}).values()
        )
        if needs_raw_base and not self.raw_base:
            object.__setattr__(self, "raw_base", True)
        if self.line_read is not None:
            if not isinstance(self.line_read, dict):
                raise ValueError("line_read must be a JSON object")
            profile = self.line_read.get("profile")
            if profile is not None and profile not in ("aml", "compact", "elastic"):
                raise ValueError("line_read profile must be 'aml', 'compact' or 'elastic'")
            if not self.raw_base:
                raise ValueError("line_read needs raw_base")
        if self.decision is not None and (
            self.line_read is None
            or not (self.decision.get("base_url") or self.decision.get("base_url_env"))
        ):
            raise ValueError("decision needs line_read and a base_url or base_url_env")
        if self.background_compile is not None:
            b = self.background_compile
            if not all(
                isinstance(b.get(k, 1), int | float) and b.get(k, 1) >= 0
                for k in ("search_wait", "idle_tail")
            ):
                raise ValueError("background_compile search_wait and idle_tail must be >= 0")
        w = self.compile_window
        if not 1 <= w.get("soft", 0) <= w.get("hard", 0):
            raise ValueError("compile_window needs 1 <= soft <= hard")
        if w.get("measure", "messages") not in ("messages", "chars"):
            raise ValueError("compile_window measure must be 'messages' or 'chars'")
        if "max_chars_per_user" in w and not (
            type(w["max_chars_per_user"]) is int and w["max_chars_per_user"] >= 1
        ):
            raise ValueError("compile_window max_chars_per_user must be an integer >= 1")
        if "max_messages" in w and not (type(w["max_messages"]) is int and w["max_messages"] >= 1):
            raise ValueError("compile_window max_messages must be an integer >= 1")
        if self.search_mode not in ("path_a", "baseline"):
            raise ValueError("search_mode must be 'path_a' or 'baseline'")
        if self.policy_profile not in POLICY_PROFILES:
            raise ValueError(
                "policy_profile must be 'aml_benchmark' or 'production_assistant'"
            )
        if self.tenant_isolation not in ("shared", "per_user"):
            raise ValueError("tenant_isolation must be 'shared' or 'per_user'")
        if self.hyde not in ("off", "fallback", "augmented"):
            raise ValueError("hyde must be off, fallback or augmented")
        if self.compiler.get("type") not in ("command", "openai"):
            raise ValueError("compiler.type must be 'command' or 'openai'")
        if type(self.compile_concurrency) is not int or not 1 <= self.compile_concurrency <= 64:
            raise ValueError("compile_concurrency must be an integer in [1, 64]")
        if self.embedding and self.embedding.get("type") not in (
            "fastembed",
            "openai",
            "gemini",
            "ark",
        ):
            raise ValueError("embedding.type must be fastembed, openai, gemini or ark")
        if type(self.context_messages) is not int or not 0 <= self.context_messages <= 200:
            raise ValueError("context_messages must be an integer in [0, 200]")
        if self.admin_token_env is not None and (
            not isinstance(self.admin_token_env, str) or not self.admin_token_env.strip()
        ):
            raise ValueError("admin_token_env must be a nonempty string")
        if self.scoped_tokens_env is not None and (
            not isinstance(self.scoped_tokens_env, str) or not self.scoped_tokens_env.strip()
        ):
            raise ValueError("scoped_tokens_env must be a nonempty string")
        if self.privacy is not None:
            if not isinstance(self.privacy, dict):
                raise ValueError("privacy must be a JSON object")
            allowed_privacy = {
                "ingest_mode",
                "reject_on_secret",
                "cloud_redact_credentials",
                "cloud_redact_pii",
            }
            unknown = set(self.privacy) - allowed_privacy
            if unknown:
                raise ValueError(f"unknown privacy config keys: {sorted(unknown)}")
            ingest_mode = self.privacy.get("ingest_mode", "off")
            if ingest_mode not in ("off", "credentials", "strict_pii"):
                raise ValueError("privacy.ingest_mode must be 'off', 'credentials' or 'strict_pii'")
            for bk in ("reject_on_secret", "cloud_redact_credentials", "cloud_redact_pii"):
                if bk in self.privacy and not isinstance(self.privacy[bk], bool):
                    raise ValueError(f"privacy.{bk} must be a boolean")
        for spec_name, spec in (
            ("compiler", self.compiler),
            ("embedding", self.embedding),
            ("decision", self.decision),
        ):
            if isinstance(spec, dict) and "trust_zone" in spec:
                if spec["trust_zone"] not in ("local", "cloud"):
                    raise ValueError(f"{spec_name}.trust_zone must be 'local' or 'cloud'")

    @classmethod
    def load(cls, path: Path | str) -> RuntimeConfig:
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        data_dir = Path(data.pop("data_dir"))
        if not data_dir.is_absolute():
            data_dir = (source.parent / data_dir).resolve()
        policy = ReadPolicy(**data.pop("read_policy", {}))
        return cls(data_dir=data_dir, read_policy=policy, **data)
