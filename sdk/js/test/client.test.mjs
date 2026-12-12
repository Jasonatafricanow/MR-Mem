import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";

import {
  MrMemAuthError,
  MrMemClient,
  MrMemValidationError,
  normalizeTimestampMs,
} from "../index.mjs";

async function withMockServer(fn) {
  const captured = [];
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const raw = Buffer.concat(chunks).toString("utf8");
    const body = raw ? JSON.parse(raw) : {};
    captured.push({
      method: req.method,
      path: req.url,
      auth: req.headers.authorization || null,
      mode: req.headers["x-mrmem-search-mode"] || null,
      policy: req.headers["x-mrmem-policy-profile"] || null,
      compileProfile: req.headers["x-mrmem-compile-profile"] || null,
      body,
    });

    const send = (code, obj) => {
      const payload = JSON.stringify(obj);
      res.writeHead(code, { "Content-Type": "application/json" });
      res.end(payload);
    };

    if (req.method === "GET" && req.url === "/health") {
      return send(200, { status: "ok" });
    }
    if (req.url === "/add") {
      return send(200, {
        success: true,
        request_id: body.request_id,
        user_id: body.user_id,
        session_id: body.session_id,
        blocks: 1,
      });
    }
    if (req.url === "/search") {
      return send(200, {
        data: [
          { id: "meta:no_recorded_evidence", content: "empty", score: 0.0 },
          { id: "meta:forgotten_tombstone", content: "forgotten", score: 1.0 },
          { id: "line:1", content: "real hit", score: 0.9 },
        ],
      });
    }
    if (req.url === "/discover") {
      return send(200, { data: [{ id: "logic:1", content: "mechanism" }] });
    }
    if (req.url === "/admin/purge" || req.url === "/admin/flush") {
      if (req.headers.authorization === "Bearer bad-tok") {
        return send(403, { error: "forbidden" });
      }
      return send(200, { status: "ok" });
    }
    if (req.url === "/v1/export/memories") {
      return send(200, { user_id: body.user_id, total: 1, data: [{ memory_id: "m1" }] });
    }
    if (req.url === "/v1/export/segments") {
      return send(200, { user_id: body.user_id, total: 1, data: [{ thread_id: "t1" }] });
    }
    if (req.url === "/v1/export/evidence") {
      return send(200, { user_id: body.user_id, total: 1, data: [{ record_id: "r1" }] });
    }
    return send(404, { error: "not found" });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  try {
    await fn({ baseUrl, captured });
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

test("normalizeTimestampMs handles ms, Date, ISO-8601, null/undefined, and rejects invalid", () => {
  assert.equal(normalizeTimestampMs(null), undefined);
  assert.equal(normalizeTimestampMs(undefined), undefined);
  assert.equal(normalizeTimestampMs(1704067200000), 1704067200000);
  assert.equal(normalizeTimestampMs(1704067200000.8), 1704067200000);

  const iso = "2026-12-09T13:04:11+02:00";
  const expected = Date.parse(iso);
  assert.equal(normalizeTimestampMs(iso), expected);
  assert.equal(normalizeTimestampMs("2026-12-09T11:04:11Z"), expected);
  assert.equal(normalizeTimestampMs(new Date(expected)), expected);

  assert.throws(() => normalizeTimestampMs(true), MrMemValidationError);
  assert.throws(() => normalizeTimestampMs(Number.NaN), MrMemValidationError);
  assert.throws(() => normalizeTimestampMs("2026-12-09T13:04:11"), MrMemValidationError);
});

test("add and addTurn normalize ISO-8601 to Unix ms and omit absent timestamps", async () => {
  await withMockServer(async ({ baseUrl, captured }) => {
    const client = new MrMemClient(baseUrl, { userId: "alice", token: "main-tok" });
    const rec = await client.add({
      sessionId: "s1",
      messages: [
        { role: "user", content: "hello", timestamp: "2026-12-09T13:04:11+02:00" },
        { role: "assistant", content: "world", timestamp: null },
        { role: "user", content: "no ts key" },
      ],
    });
    assert.equal(rec.success, true);
    assert.match(rec.request_id, /^req-[0-9a-f]{24}$/);
    const addReq = captured.at(-1);
    assert.equal(addReq.auth, "Bearer main-tok");
    assert.equal(addReq.body.messages[0].timestamp, Date.parse("2026-12-09T13:04:11+02:00"));
    assert.equal("timestamp" in addReq.body.messages[1], false);
    assert.equal("timestamp" in addReq.body.messages[2], false);

    const turnRec = await client.addTurn("question", "answer", {
      sessionId: "s2",
      occurredAt: "2026-12-09T11:04:11Z",
      compileProfile: "coding",
    });
    assert.equal(turnRec.success, true);
    const turnReq = captured.at(-1);
    assert.equal(turnReq.body.messages.length, 2);
    assert.equal(turnReq.body.messages[0].timestamp, Date.parse("2026-12-09T11:04:11Z"));
    assert.equal(turnReq.body.messages[1].timestamp, Date.parse("2026-12-09T11:04:11Z"));
    assert.equal(turnReq.body.compile_profile, "work");
    assert.equal(turnReq.compileProfile, "work");

    await assert.rejects(
      () =>
        client.add({
          sessionId: "s3",
          messages: [{ role: "user", content: "hi" }],
          compileProfile: "invalid-profile",
        }),
      MrMemValidationError,
    );
  });
});

test("search injects profile=elastic only on path_a; discover never injects profile", async () => {
  await withMockServer(async ({ baseUrl, captured }) => {
    const client = new MrMemClient(baseUrl, { userId: "alice" });

    // path_a search injects profile="elastic" and defaults to frontier (no as_of)
    const clean = await client.searchClean("hello");
    const searchReq = captured.at(-1);
    assert.equal(searchReq.body.profile, "elastic");
    assert.equal("as_of" in searchReq.body, false);
    assert.equal(searchReq.mode, "path_a");
    assert.equal(searchReq.policy, "production_assistant");

    // meta:no_recorded_evidence filtered; meta:forgotten_tombstone preserved
    assert.deepEqual(
      clean.data.map((x) => x.id),
      ["meta:forgotten_tombstone", "line:1"],
    );

    // raw search (filterEmptyMeta=false) keeps all items
    const raw = await client.search("hello", { asOf: "2026-12-09T12:00:00Z" });
    assert.equal(captured.at(-1).body.as_of, "2026-12-09T12:00:00Z");
    assert.equal(raw.data.length, 3);

    // baseline search does NOT inject profile
    await client.search("hello", { searchMode: "baseline" });
    assert.equal("profile" in captured.at(-1).body, false);

    // discover NEVER injects profile
    await client.discover("why did compaction trigger");
    const discReq = captured.at(-1);
    assert.equal(discReq.path, "/discover");
    assert.equal("profile" in discReq.body, false);
  });
});

test("dual-token privilege separation, env fallback, exclusiveInstance guard, and auth errors", async () => {
  await withMockServer(async ({ baseUrl, captured }) => {
    process.env.TEST_JS_MAIN_TOK = "env-main";
    process.env.TEST_JS_ADMIN_TOK = "env-admin";
    try {
      const client = new MrMemClient(baseUrl, {
        userId: "alice",
        tokenEnv: "TEST_JS_MAIN_TOK",
        adminTokenEnv: "TEST_JS_ADMIN_TOK",
      });
      await client.purge({ sessionId: "s1" });
      assert.equal(captured.at(-1).auth, "Bearer env-admin");
      await client.flush();
      assert.equal(captured.at(-1).auth, "Bearer env-admin");

      // Fallback to main token when adminToken is absent
      const fallback = new MrMemClient(baseUrl, { userId: "alice", token: "main-only" });
      await fallback.purge({ recordIds: ["r1"] });
      assert.equal(captured.at(-1).auth, "Bearer main-only");
      await fallback.flush();
      assert.equal(captured.at(-1).auth, "Bearer main-only");

      // flush() without userId requires exclusiveInstance=true
      const noUser = new MrMemClient(baseUrl, { token: "main-only" });
      await assert.rejects(() => noUser.flush(), MrMemValidationError);
      const exclusive = new MrMemClient(baseUrl, {
        token: "main-only",
        exclusiveInstance: true,
      });
      await exclusive.flush();
      assert.deepEqual(captured.at(-1).body, {});

      // 403 maps to MrMemAuthError
      const bad = new MrMemClient(baseUrl, { userId: "alice", token: "bad-tok" });
      await assert.rejects(() => bad.purge({ sessionId: "s1" }), MrMemAuthError);
    } finally {
      delete process.env.TEST_JS_MAIN_TOK;
      delete process.env.TEST_JS_ADMIN_TOK;
    }
  });
});

test("exportMemories, exportSegments, and exportEvidence send exact /v1/export/* payloads", async () => {
  await withMockServer(async ({ baseUrl, captured }) => {
    const client = new MrMemClient(baseUrl, { userId: "alice", token: "tok" });

    const mems = await client.exportMemories({
      occurredFrom: "2026-01-01",
      occurredTo: "2026-12-31",
      includeSegments: true,
      limit: 25,
    });
    assert.equal(mems.total, 1);
    const mReq = captured.at(-1);
    assert.equal(mReq.path, "/v1/export/memories");
    assert.equal(mReq.policy, "production_assistant");
    assert.equal(mReq.body.occurred_from, "2026-01-01");
    assert.equal(mReq.body.occurred_to, "2026-12-31");
    assert.equal(mReq.body.include_segments, true);
    assert.equal(mReq.body.limit, 25);

    const segs = await client.exportSegments({ offset: 5, limit: 10 });
    assert.equal(segs.total, 1);
    assert.equal(captured.at(-1).path, "/v1/export/segments");
    assert.equal(captured.at(-1).body.offset, 5);

    const evBatch = await client.exportEvidence({
      recordIds: ["r1", "r2"],
      expectedFingerprints: { r1: "abc" },
    });
    assert.equal(evBatch.total, 1);
    assert.equal(captured.at(-1).path, "/v1/export/evidence");
    assert.deepEqual(captured.at(-1).body.record_ids, ["r1", "r2"]);
    assert.deepEqual(captured.at(-1).body.expected_fingerprints, { r1: "abc" });

    const evRef = await client.exportEvidence({
      memoryId: "m1",
      refIndex: 0,
      expectedFingerprint: "def",
    });
    assert.equal(evRef.total, 1);
    assert.equal(captured.at(-1).body.memory_id, "m1");
    assert.equal(captured.at(-1).body.ref_index, 0);
    assert.equal(captured.at(-1).body.expected_fingerprint, "def");
  });
});
