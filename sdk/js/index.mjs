import crypto from "node:crypto";

const EMPTY_META_ID = "meta:no_recorded_evidence";
const TZ_SUFFIX_RE = /(?:Z|[+-]\d{2}:?\d{2})$/i;
const COMPILE_PROFILE_ALIASES = Object.freeze({
  legacy: "legacy",
  aml: "legacy",
  companion: "companion",
  chat: "companion",
  life: "companion",
  personal: "companion",
  work: "work",
  build: "work",
  coding: "work",
  writing: "work",
});

function normalizeCompileProfile(value) {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== "string" || !value.trim()) {
    throw new MrMemValidationError("compileProfile must be a nonempty string");
  }
  const key = value.trim().toLowerCase();
  const canon = COMPILE_PROFILE_ALIASES[key];
  if (!canon) {
    throw new MrMemValidationError(
      `Unsupported compileProfile ${JSON.stringify(value)}; valid values: ${Object.keys(COMPILE_PROFILE_ALIASES).sort().join(", ")}`,
    );
  }
  return canon;
}

export class MrMemError extends Error {
  constructor(message, { statusCode = null } = {}) {
    super(message);
    this.name = "MrMemError";
    this.statusCode = statusCode;
  }
}

export class MrMemUnavailable extends MrMemError {
  constructor(message, opts) {
    super(message, opts);
    this.name = "MrMemUnavailable";
  }
}

export class MrMemAuthError extends MrMemError {
  constructor(message, opts) {
    super(message, opts);
    this.name = "MrMemAuthError";
  }
}

export class MrMemValidationError extends MrMemError {
  constructor(message, opts) {
    super(message, opts);
    this.name = "MrMemValidationError";
  }
}

/**
 * Normalize a timestamp into Unix milliseconds integer, or undefined if omitted.
 * Omitted timestamp keeps time_given=False on MR-Mem.
 */
export function normalizeTimestampMs(value) {
  if (value === null || value === undefined) {
    return undefined;
  }
  if (typeof value === "boolean") {
    throw new MrMemValidationError("timestamp must not be a boolean");
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new MrMemValidationError("timestamp must be a finite number");
    }
    return Math.trunc(value);
  }
  if (value instanceof Date) {
    const ms = value.getTime();
    if (!Number.isFinite(ms)) {
      throw new MrMemValidationError("invalid Date timestamp");
    }
    return Math.trunc(ms);
  }
  if (typeof value === "string") {
    const raw = value.trim();
    if (!raw) {
      throw new MrMemValidationError("timestamp string must be nonempty");
    }
    if (!TZ_SUFFIX_RE.test(raw)) {
      throw new MrMemValidationError("ISO-8601 timestamp string must include timezone");
    }
    const ms = Date.parse(raw);
    if (!Number.isFinite(ms)) {
      throw new MrMemValidationError(`invalid ISO-8601 timestamp: ${value}`);
    }
    return Math.trunc(ms);
  }
  throw new MrMemValidationError(`unsupported timestamp type: ${typeof value}`);
}

function formatAsOf(value) {
  if (value instanceof Date) {
    const ms = value.getTime();
    if (!Number.isFinite(ms)) {
      throw new MrMemValidationError("asOf Date must be valid");
    }
    return value.toISOString();
  }
  if (typeof value === "string") {
    const raw = value.trim();
    if (!raw) {
      throw new MrMemValidationError("asOf string must be nonempty");
    }
    return raw;
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return Math.trunc(value);
  }
  throw new MrMemValidationError(`unsupported asOf type: ${typeof value}`);
}

function validateBaseUrl(baseUrl) {
  if (typeof baseUrl !== "string" || !baseUrl.trim()) {
    throw new MrMemValidationError("baseUrl must be a nonempty HTTP(S) URL");
  }
  const cleaned = baseUrl.trim().replace(/\/+$/, "");
  let parsed;
  try {
    parsed = new URL(cleaned);
  } catch (err) {
    throw new MrMemValidationError(`invalid MR-Mem baseUrl: ${baseUrl}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new MrMemValidationError(`baseUrl must use http or https: ${baseUrl}`);
  }
  if (parsed.username || parsed.password) {
    throw new MrMemValidationError("baseUrl must not embed credentials");
  }
  if (parsed.search || parsed.hash) {
    throw new MrMemValidationError("baseUrl must not contain query or hash");
  }
  return cleaned;
}

function stableJson(value) {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map(stableJson).join(",")}]`;
  }
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableJson(value[k])}`).join(",")}}`;
}

export class MrMemClient {
  constructor(
    baseUrl,
    {
      userId = null,
      token = null,
      tokenEnv = null,
      adminToken = null,
      adminTokenEnv = null,
      timeoutMs = 120000,
      exclusiveInstance = false,
      policyProfile = "production_assistant",
      searchMode = "path_a",
      readProfile = "elastic",
      fetchImpl = null,
    } = {},
  ) {
    this.baseUrl = validateBaseUrl(baseUrl);
    this.userId = userId;
    this.token = token;
    this.tokenEnv = tokenEnv;
    this.adminToken = adminToken;
    this.adminTokenEnv = adminTokenEnv;
    this.timeoutMs = Number(timeoutMs);
    this.exclusiveInstance = Boolean(exclusiveInstance);
    this.policyProfile = policyProfile;
    this.searchMode = searchMode;
    this.readProfile = readProfile;
    this._fetch = fetchImpl || globalThis.fetch;
  }

  _resolveToken() {
    if (typeof this.token === "string" && this.token.trim()) {
      return this.token.trim();
    }
    if (this.tokenEnv && typeof process !== "undefined" && process.env) {
      const val = (process.env[this.tokenEnv] || "").trim();
      if (val) return val;
    }
    return null;
  }

  _resolveAdminToken() {
    if (typeof this.adminToken === "string" && this.adminToken.trim()) {
      return this.adminToken.trim();
    }
    if (this.adminTokenEnv && typeof process !== "undefined" && process.env) {
      const val = (process.env[this.adminTokenEnv] || "").trim();
      if (val) return val;
    }
    return this._resolveToken();
  }

  _resolveUserId(userId) {
    const uid = userId !== undefined && userId !== null ? userId : this.userId;
    if (typeof uid !== "string" || !uid.trim()) {
      throw new MrMemValidationError("userId must be a nonempty string");
    }
    return uid;
  }

  async _request(method, path, { payload = null, extraHeaders = null, useAdminToken = false } = {}) {
    const url = `${this.baseUrl}${path}`;
    const headers = { Accept: "application/json" };
    const tok = useAdminToken ? this._resolveAdminToken() : this._resolveToken();
    if (tok) {
      headers.Authorization = `Bearer ${tok}`;
    }
    if (extraHeaders) {
      Object.assign(headers, extraHeaders);
    }
    const init = {
      method,
      headers,
      redirect: "error",
      signal: AbortSignal.timeout(this.timeoutMs),
    };
    if (payload !== null) {
      headers["Content-Type"] = "application/json; charset=utf-8";
      init.body = JSON.stringify(payload);
    }

    let resp;
    try {
      resp = await this._fetch(url, init);
    } catch (err) {
      throw new MrMemUnavailable(`MR-Mem request to ${path} failed: ${err?.message || err}`);
    }

    const text = await resp.text();
    if (!resp.ok) {
      const msg = `HTTP ${resp.status} from ${path}: ${text.slice(0, 400)}`;
      if (resp.status === 401 || resp.status === 403) {
        throw new MrMemAuthError(msg, { statusCode: resp.status });
      }
      if (resp.status === 400 || resp.status === 422) {
        throw new MrMemValidationError(msg, { statusCode: resp.status });
      }
      throw new MrMemUnavailable(msg, { statusCode: resp.status });
    }

    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new MrMemUnavailable(`invalid JSON response from ${path}`);
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new MrMemUnavailable(`expected JSON object from ${path}`);
    }
    return parsed;
  }

  async health() {
    return this._request("GET", "/health");
  }

  async add({
    messages,
    sessionId,
    requestId = null,
    userId = null,
    compileProfile = null,
  } = {}) {
    const uid = this._resolveUserId(userId);
    if (typeof sessionId !== "string" || !sessionId.trim()) {
      throw new MrMemValidationError("sessionId must be a nonempty string");
    }
    if (!Array.isArray(messages) || messages.length === 0) {
      throw new MrMemValidationError("messages must be a nonempty array");
    }
    const normalized = messages.map((msg, idx) => {
      if (!msg || typeof msg !== "object" || Array.isArray(msg)) {
        throw new MrMemValidationError(`messages[${idx}] must be an object`);
      }
      const item = { ...msg };
      if ("timestamp" in item) {
        const tsMs = normalizeTimestampMs(item.timestamp);
        if (tsMs === undefined) {
          delete item.timestamp;
        } else {
          item.timestamp = tsMs;
        }
      }
      return item;
    });

    let reqId = requestId;
    if (reqId === null || reqId === undefined) {
      const canonical = stableJson({
        user_id: uid,
        session_id: sessionId,
        messages: normalized,
      });
      const digest = crypto.createHash("sha256").update(canonical, "utf8").digest("hex");
      reqId = `req-${digest.slice(0, 24)}`;
    } else if (typeof reqId !== "string" || !reqId.trim()) {
      throw new MrMemValidationError("requestId must be a nonempty string");
    }

    const body = {
      request_id: reqId,
      user_id: uid,
      session_id: sessionId,
      messages: normalized,
    };
    let extraHeaders = null;
    if (compileProfile !== null && compileProfile !== undefined) {
      const prof = normalizeCompileProfile(compileProfile);
      body.compile_profile = prof;
      extraHeaders = { "X-MRMem-Compile-Profile": prof };
    }
    const receipt = await this._request("POST", "/add", { payload: body, extraHeaders });
    if (
      receipt.success !== true ||
      receipt.request_id !== reqId ||
      receipt.user_id !== uid ||
      receipt.session_id !== sessionId
    ) {
      throw new MrMemUnavailable(`unexpected /add receipt: ${JSON.stringify(receipt)}`);
    }
    return receipt;
  }

  async addTurn(
    userMessage,
    assistantMessage,
    {
      sessionId = "default",
      turnId = null,
      occurredAt = undefined,
      userId = null,
      compileProfile = null,
    } = {},
  ) {
    const tsMs = occurredAt === undefined ? Date.now() : normalizeTimestampMs(occurredAt);
    const mUser = { role: "user", content: userMessage };
    const mAsst = { role: "assistant", content: assistantMessage };
    if (tsMs !== undefined) {
      mUser.timestamp = tsMs;
      mAsst.timestamp = tsMs;
    }
    return this.add({
      messages: [mUser, mAsst],
      sessionId,
      requestId: turnId,
      userId,
      compileProfile,
    });
  }

  async search(
    query,
    {
      topK = 20,
      asOf = null,
      options = null,
      filterEmptyMeta = false,
      policyProfile = null,
      searchMode = null,
      readProfile = undefined,
      userId = null,
    } = {},
  ) {
    const uid = this._resolveUserId(userId);
    if (typeof query !== "string" || !query.trim()) {
      throw new MrMemValidationError("query must be a nonempty string");
    }
    const effectiveMode = searchMode || this.searchMode;
    const effectivePolicy = policyProfile || this.policyProfile;
    const effectiveReadProfile = readProfile === undefined ? this.readProfile : readProfile;

    const body = {
      user_id: uid,
      query,
      top_k: Math.trunc(topK),
    };
    if (asOf !== null && asOf !== undefined) {
      body.as_of = formatAsOf(asOf);
    }
    if (options !== null && options !== undefined) {
      body.options = Array.from(options);
    }
    if (effectiveMode === "path_a" && effectiveReadProfile) {
      body.profile = effectiveReadProfile;
    }

    const res = await this._request("POST", "/search", {
      payload: body,
      extraHeaders: {
        "X-MRMem-Search-Mode": effectiveMode,
        "X-MRMem-Policy-Profile": effectivePolicy,
      },
    });
    if (filterEmptyMeta && Array.isArray(res.data)) {
      return {
        ...res,
        data: res.data.filter(
          (item) => !(item && typeof item === "object" && String(item.id || "") === EMPTY_META_ID),
        ),
      };
    }
    return res;
  }

  async searchClean(query, opts = {}) {
    return this.search(query, { ...opts, filterEmptyMeta: true });
  }

  async discover(query, { topK = 2, asOf = null, userId = null } = {}) {
    const uid = this._resolveUserId(userId);
    if (typeof query !== "string" || !query.trim()) {
      throw new MrMemValidationError("query must be a nonempty string");
    }
    const body = {
      user_id: uid,
      query,
      top_k: Math.trunc(topK),
    };
    if (asOf !== null && asOf !== undefined) {
      body.as_of = formatAsOf(asOf);
    }
    // Never inject "profile" into /discover (V_logic orthogonal endpoint).
    return this._request("POST", "/discover", { payload: body });
  }

  async purge({ sessionId = null, recordIds = null, userId = null } = {}) {
    const uid = this._resolveUserId(userId);
    const body = { user_id: uid };
    if (sessionId !== null && sessionId !== undefined) {
      body.session_id = sessionId;
    }
    if (recordIds !== null && recordIds !== undefined) {
      body.record_ids = Array.from(recordIds);
    }
    return this._request("POST", "/admin/purge", { payload: body, useAdminToken: true });
  }

  async flush({ userId = null } = {}) {
    const targetUid = userId !== null && userId !== undefined ? userId : this.userId;
    let body;
    if (targetUid === null || targetUid === undefined) {
      if (!this.exclusiveInstance) {
        throw new MrMemValidationError(
          "flushing all users requires exclusiveInstance=true or an explicit userId",
        );
      }
      body = {};
    } else {
      body = { user_id: targetUid };
    }
    return this._request("POST", "/admin/flush", { payload: body, useAdminToken: true });
  }

  async exportMemories({
    userId = null,
    asOf = null,
    occurredFrom = null,
    occurredTo = null,
    memoryIds = null,
    activeOnly = true,
    includeSegments = false,
    offset = 0,
    limit = 50,
    policyProfile = null,
  } = {}) {
    const uid = this._resolveUserId(userId);
    const body = {
      user_id: uid,
      active_only: Boolean(activeOnly),
      include_segments: Boolean(includeSegments),
      offset: Math.trunc(offset),
      limit: Math.trunc(limit),
    };
    if (asOf !== null && asOf !== undefined) body.as_of = formatAsOf(asOf);
    if (occurredFrom !== null && occurredFrom !== undefined) body.occurred_from = occurredFrom;
    if (occurredTo !== null && occurredTo !== undefined) body.occurred_to = occurredTo;
    if (memoryIds !== null && memoryIds !== undefined) body.memory_ids = Array.from(memoryIds);
    return this._request("POST", "/v1/export/memories", {
      payload: body,
      extraHeaders: { "X-MRMem-Policy-Profile": policyProfile || this.policyProfile },
    });
  }

  async exportSegments({
    userId = null,
    asOf = null,
    offset = 0,
    limit = 50,
    policyProfile = null,
  } = {}) {
    const uid = this._resolveUserId(userId);
    const body = {
      user_id: uid,
      offset: Math.trunc(offset),
      limit: Math.trunc(limit),
    };
    if (asOf !== null && asOf !== undefined) body.as_of = formatAsOf(asOf);
    return this._request("POST", "/v1/export/segments", {
      payload: body,
      extraHeaders: { "X-MRMem-Policy-Profile": policyProfile || this.policyProfile },
    });
  }

  async exportEvidence({
    userId = null,
    asOf = null,
    recordIds = null,
    expectedFingerprints = null,
    memoryId = null,
    refIndex = null,
    expectedFingerprint = null,
    policyProfile = null,
  } = {}) {
    const uid = this._resolveUserId(userId);
    const body = { user_id: uid };
    if (asOf !== null && asOf !== undefined) body.as_of = formatAsOf(asOf);
    if (recordIds !== null && recordIds !== undefined) {
      body.record_ids = Array.from(recordIds);
      if (expectedFingerprints !== null && expectedFingerprints !== undefined) {
        body.expected_fingerprints = { ...expectedFingerprints };
      }
    } else {
      if (memoryId !== null && memoryId !== undefined) body.memory_id = memoryId;
      if (refIndex !== null && refIndex !== undefined) body.ref_index = Math.trunc(refIndex);
      if (expectedFingerprint !== null && expectedFingerprint !== undefined) {
        body.expected_fingerprint = expectedFingerprint;
      }
    }
    return this._request("POST", "/v1/export/evidence", {
      payload: body,
      extraHeaders: { "X-MRMem-Policy-Profile": policyProfile || this.policyProfile },
    });
  }
}
