# WorkBench host/user-context adapter contract

> Detailed rationale, state authority and full flow: [WORKBENCH_DESIGN_RATIONALE.md](WORKBENCH_DESIGN_RATIONALE.md).

Status:
- **Topology A (In-Process `SourceRef` Library Seam — defined below)**: `HostMemoryEngine`, `UserContextBinder`, and `WorkbenchEventSourceReader` are implemented and offline-verified (`tests/test_workbench_host.py`, `tests/test_host_seam_tools_1207.py`), not yet connected directly to a live in-process WorkBench SQL resolver.
- **Topology B (Production Cross-Process Managed HTTP Sidecar — [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md))**: Live `Agent-WorkBench` deployments integrate with MR-Mem over authenticated HTTP (`POST /v1/memory/{add,search,session_search,sleep,export_timeline,purge}`) using Mode A `<mr_mem_proposal>` zero-LLM writes, `task_memory_links`, and verbatim `spans` hydration (`include_spans=true` under authorized scope). Both topologies enforce the exact same three-state ownership invariant below: MR-Mem never mutates WorkBench business SQL, task statuses, approvals, or delegation policies.

Aligns with [ADR-0001](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md), [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md), and Mind-Runtime ADR-0036 Decision 3 & Step P.

## Three-state ownership

- **Agent-WorkBench SQL** owns business tasks, durable business-event inbox,
  timers, approvals, outgoing delivery intents and task history.
- **Agent Host** owns Sessions/Runs, tool invocation/suspension/resumption and
  execution credentials. MR's cognitive WakeSignal is not a host Run.
- **Mind Runtime** owns cognition, state/intent/policy projections and
  cognitive wake semantics; it does NOT become the transport or Run scheduler.
- **MR-Mem** owns accepted semantic memory, retrieval, Thread/LCE and provenance;
  neither business task state nor Agent Session can be restored from memory.

Reference: Anthropic, *Building always-on agents*, 2026-11-13,
https://claude.com/resources/articles/building-always-on-agents

## Scoped host adapter

- Host must authenticate the principal from verified transport metadata;
  an LLM-supplied ID/role/token is not an identity claim.
- `UserContextBinder.bind` authorizes exactly one `Scope(USER, user_id)` and
  one `memory.read` or `memory.write` capability. It does not grant a
  permanent token.
- `WorkbenchEventSourceReader` (single-namespace) and `RoutingHostSourceReader`
  (multi-namespace over `HostRecordResolver`, with `wrap_workbench_resolver`
  for `agent-workbench.task-event`) take an explicit current `authorizer` and
  recheck its authorization on **every** `current_ref` and `render_source`
  (rechecked again before hydration to close revocation races). Unregistered
  namespaces and cross-scope/workspace references are rejected before touching
  host resolvers; revocation after context creation must fail closed
  (`PermissionError`).
- `assert_experiential_source` blocks operational receipts/acknowledgements
  (namespace suffixes `.op-receipt`, `.delivery-ack`, `.run-status`,
  `.timer-tick` or `source_kind` in `operational_receipt`, `delivery_ack`,
  `tool_status`, `run_outcome`, `timer_tick`) from entering semantic memory.
- Its `WorkbenchEventResolver` receives the verified `BoundUserContext`
  and MUST check task/event-level visibility, retention and deletion at SQL
  access time; a shared workspace does not imply full visibility.
- SourceRef namespace: `agent-workbench.task-event`, session ID is the
  WorkBench workspace, record ID is the task event ID, revision/fingerprint
  denotes the exact durable event. No second raw-transcript storage.
- The Agent sees exactly two MR-Mem tools: `write` and `search` (decided
  2026-11-09). The Agent that is doing the work writes what it understood in
  that same turn, using the context it already has; there is no memory outbox
  and no second model that re-judges the turn afterwards. `write` carries a
  `SourceRef` pointer, never a copy of the raw text. `search` returns the SB
  and its source passage together; there is no separate `read`, and the source
  passage is served only through the rechecking reader above. Raw task updates
  and operational receipts do **not** automatically become semantic memories.
- Memory lag or failure does not block SQL task update, and a stale memory
  result does not override SQL current status.

## Event / Run handshake

WorkBench may submit a stable `event_id` with an `origin` and optional
`task_id`. The Agent Host returns an opaque `run_ref`/`session_ref`
and a **Run outcome**. WorkBench stores only references and business-visible
outcomes, never serialized Host Session or tool call internals.

For an approval-deferred tool call: Host persists the Session and deferred
tool token, WorkBench records an approval request and notification, and the
authorized response creates a new event. Only the Host can resume the saved
Session and re-check tool permission. A business `WAITING` state does not
mean the Agent Host is itself in a suspended tool call.

**Operational feedback is not experiential authority.** Successful tool
delivery/acknowledgement alone must not be admitted as a user emotion,
preference, changed relationship or long-term user commitment.

## In-process host seam & Agent tool facade (`host_seam.py`)

- `HostMemoryEngine` owns one canonical MR-Mem database (`MemoryCore`), a
  generation-aware lexical `BM25RetrievalProvider` (optionally RRF-fused with
  `extra_retrieval` via `1/(60+rank)`), optional LCE (`lce=None` works out of
  the box with zero `lce-core` dependency), and a default `ReadPolicy` that
  returns compiled SBs together with reauthorized host source passages in one
  `search` call (`include_source_text=True`, `source_text_for_hits=True`,
  `projection_shape="matter"`).
- `HostMemoryEngine.bind_session(...)` issues a `BoundMemorySession` bound to a
  single authenticated principal, workspace, `Scope(USER, user_id)` and
  capability (`memory.read` or `memory.write`).
- Host governance hooks (ADR-0036 Step P, host-only, never exposed as LLM tools):
  - `BoundMemorySession.get_by_id(memory_id)` requires `memory.read`, rechecks
    authorization, returns `None` for cross-scope IDs, and preserves full
    `MemoryLifecycle` (`ACTIVE`, `SUPERSEDED`, `INVALIDATED`, `ARCHIVED`).
  - `BoundMemorySession.invalidate_source(ref, deleted=...)` requires
    `memory.write`, rechecks authorization, invalidates affected memories via
    `canonical.invalidate_source`, and bumps the engine's retrieval generation.
- Online Agent tool facade:
  - `agent_memory_tool_schemas()` exports exactly two strict JSON Schemas
    (`memory_write` and `memory_search`, `additionalProperties: False`) with
    **no** identity or scope fields (`user_id`, `principal_id`, `workspace_id`,
    `scope`, `capability`).
  - `dispatch_agent_memory_tool(session, tool_name, arguments)` rejects unknown
    tool names and any undeclared/injected arguments (`ValueError`).
  - `BoundMemorySession.search(..., as_of=...)` supports bitemporal historical
    replay over memories that were `ACTIVE` at `cutoff` (including those later
    `SUPERSEDED` or `INVALIDATED` at HEAD) while enforcing `ref.occurred_at <=
    cutoff` and live host reauthorization during source hydration.

## Tests

- `python -m unittest tests.test_workbench_host`
- `pytest tests/test_host_seam_tools_1207.py -q`

Offline tests cover default-deny, read/write isolation, cross-workspace and
shared-workspace user isolation, stale revision/deletion rejection,
`invalidate_source`, post-bind grant revocation (fail-closed), retry
idempotency without spurious Thread maturity, operational receipt rejection,
bitemporal `as_of` replay across `SUPERSEDED`/`INVALIDATED` transitions, and
prompt-injection argument rejection. No live production Agent Host, SQL
deployment, or LLM call is claimed.


## Progressive Delegation boundary

Normative WorkBench business contract: [ADR-0003 — Progressive Delegation](https://github.com/Jasonatafricanow/Agent-WorkBench/blob/main/docs/ADR-0003-PROGRESSIVE-DELEGATION.md).

Agent-WorkBench owns **business responsibility transfer**: the accountable
owner, current executor, work class, versioned autonomy ceiling, action
allowlist, mandatory human decisions, promotion/demotion history and Human
Action Inbox. The human is a first-class participant in the WorkBench work
loop, but is not required to be online for work already inside an approved
execution envelope.

MR-Mem may retrieve historical preferences and evidence that help the Host
interpret a task or recommend a work-class policy. It MUST NOT infer, create,
widen, approve or promote execution authority. Memory is contextual evidence,
not a capability or consent token. An old semantic memory that says "the user
usually lets the Agent do this" cannot substitute for a current WorkBench
delegation profile or authenticated approval.

The Agent Host remains responsible for actual tool permissions and must
revalidate them at each tool call and deferred resume. Mind Runtime may
influence cognitive attention or recommend a review, but cannot modify
WorkBench delegation policy. WorkBench SQL is the authority for the current
responsibility assignment and policy version.
