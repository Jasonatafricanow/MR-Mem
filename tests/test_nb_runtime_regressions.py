"""Natural breakpoints and evidence ownership through the runtime's public entry points."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from mr_mem_aml import moves
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import CompileFailed, MemoryRuntime
from mr_mem_aml.server import RuntimeHost
from tests.aml_live_backend import LiveBackend
from tests.test_compile_links import FakeEmbedding
from tests.test_nb_compiler import FakeBackend


def step1(*rows):
    blocks = [
        dict(turns=turns, text=text, when="before", status="confirmed", **extra)
        for turns, text, extra in rows
    ]
    return "ANALYSIS\nJSON:\n" + json.dumps(blocks, ensure_ascii=False)


def payload(session, request, start, *messages):
    return {
        "user_id": "u",
        "session_id": session,
        "request_id": request,
        "messages": [
            {
                "role": ("user", "assistant")[i % 2],
                "content": m,
                "timestamp": 1796112000000 + (start + i) * 60000,
            }
            for i, m in enumerate(messages)
        ],
    }


def runtime(path, backend, size, **options):
    return MemoryRuntime(
        RuntimeConfig(
            data_dir=path,
            compiler={"type": "command", "argv": ["unused"]},
            compile_window={"soft": size, "hard": size, "measure": "messages"},
            raw_base=True,
            raw_pieces=True,
            **options,
        ),
        compiler=SemanticCompiler(backend, blocks=True, attempts=3),
    )


@pytest.mark.parametrize("bad_retry", ["missing", "same_text", "wrong_anchor", "past_stop"])
def test_rewrite_cross_turn_claim_before_admission(tmp_path, bad_retry):
    seats = ("M1-M2", "人安排座位。", {})
    budget = ("M3-M4", "人决定茶点预算。", {})
    parcel = ("M5-M6", "人取消快递。", {})
    mixed = "人安排座位并取消快递。"
    second = {
        "missing": step1(seats, budget),
        "same_text": step1(("M1-M2", mixed, {}), budget, parcel),
        "wrong_anchor": step1(
            ("M1-M2", seats[1], {"from": "图书馆", "to": "还书"}), budget, parcel
        ),
        "past_stop": step1(("M1-M4", "人谈座位和茶点。", {}), parcel) + "\nSTOP: M2",
    }
    backend = FakeBackend(
        [
            step1(("M1-M2,M5-M6", mixed, {}), budget),
            second[bad_retry],
            step1(seats, budget, parcel),
        ]
    )
    rt = runtime(tmp_path, backend, 6)
    try:
        result = rt.add(
            payload(
                "s",
                "req",
                0,
                "订座位。",
                "已订。",
                "茶点沿用旧预算。",
                "好。",
                "请取消快递。",
                "已取消。",
            )
        )
        assert result["blocks"] == 3
        assert len(backend.calls) == 3
        assert "previous output was invalid" in backend.calls[-1]
        assert rt.compiler.backend_calls() == {"step1": 3, "stretch": 0}
        saved = rt.core.load_all()
        assert [m.content.split(" [")[0] for m in saved if "座位" in m.content] == ["人安排座位。"]
        block = next(m for m in saved if "快递" in m.content)
        assert [ref.record_id for ref in block.provenance.source_refs] == ["req:4", "req:5"]
    finally:
        rt.close()


def test_coverage_reports_short_whole_messages_and_chinese_character_gaps():
    text = "保留报表。取消快递。"
    blocks = [{"pointers": {"own": {1: [[0, 5]]}}}]
    assert moves.coverage_gaps(blocks, ["user", "user"], ["好", text]) == [
        (0, 0, 1),
        (1, 5, len(text)),
    ]


@pytest.mark.parametrize("keep_raw", [False, True])
def test_exhausted_cross_turn_retries_never_publish_the_bad_claim(tmp_path, keep_raw):
    wrong = step1(("M1-M2,M5-M6", "人订座并取消快递。", {}), ("M3-M4", "人谈预算。", {}))
    rt = runtime(tmp_path, FakeBackend([wrong] * 3), 6, keep_raw_on_compile_failure=keep_raw)
    try:
        assert (
            rt.add(payload("s", "r", 0, "订座。", "好。", "预算。", "好。", "取消快递。", "好。"))[
                "blocks"
            ]
            == 0
        )
        assert not rt.core.load_all()
        assert len(rt.source.request_messages("r")) == 6
        # never left at the head of the queue: kept raw, or deferred for backfill
        assert not rt.source.pending("u")
        assert len(rt.source.deferred_windows("u")) == 1
    finally:
        rt.close()


def test_shared_reply_stays_searchable_without_hanging_under_either_sb(tmp_path):
    rows = [
        ("M1,M2", "人暂缓报表。", {"from": "报表先不改。", "to": "报表先不改。"}),
        ("M1,M2", "人选择 PostgreSQL。", {"from": "数据库就用", "to": "PostgreSQL。"}),
    ]
    opts = {"raw_under_sb": True, "by_stretch": True, "sbs": 1, "raw_k": 8, "sb_k": 8}
    closure = {"sbs": "o1-o2", "closed": True, "summary": "人谈到报表和数据库。"}
    backend = FakeBackend([step1(*rows), json.dumps({"stretches": [closure]})])
    rt = runtime(tmp_path, backend, 2, line_read=opts)
    try:
        rt.add(
            payload(
                "s",
                "req",
                0,
                "报表先不改。数据库就用 PostgreSQL。",
                "报表编号 REPORT777。\n\n数据库编号 DATABASE999。",
            )
        )
        assert rt.flush("u")["windows"] == 0
        assert rt.compiler.backend_calls() == {"step1": 1, "stretch": 1}
    finally:
        rt.close()

    rt = runtime(tmp_path, FakeBackend([]), 2, line_read=opts)
    try:
        (group,) = rt.source.threads("u").values()
        assert group["summary"] == closure["summary"] and len(group["members"]) == 2
        found = rt.search({"user_id": "u", "query": "PostgreSQL DATABASE999"})["data"]
        lines = [item["content"] for item in found if item["id"].startswith("line:")]
        assert any("PostgreSQL" in line for line in lines)
        assert all("REPORT777" not in line for line in lines)
        assert any("DATABASE999" in item["content"] for item in found)
    finally:
        rt.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_recover_incremental_window_without_finalizing_it(tmp_path, legacy):
    answer = step1(("M1-M2", "人安排座位。", {}), ("M3-M4", "人安排茶点。", {}))
    rt = runtime(tmp_path, FakeBackend([answer]), 4)
    try:
        job = rt.prepare_add(payload("s", "r", 0, "订座。", "好。", "加茶。", "好。"))
        compiled = rt.compile_job(job)
        assert compiled["tail"] is True
        if legacy:
            del compiled["tail"]
        wid, seqs, _ = job.window
        rt.source.put_window(wid, "u", seqs[0], seqs[-1], compiled)
    finally:
        rt.close()
    rt = runtime(tmp_path, FakeBackend([]), 4)
    try:
        restored = rt._window_job("u", final=False)
        assert restored.window[2] is True
        rt.finish_add(restored, rt.compile_job(restored))
        assert rt.stretch_calls == 0
        (group,) = rt.source.threads("u").values()
        assert len(group["members"]) == 2 and not group["summary"]
    finally:
        rt.close()


def test_stage_two_obeys_position_and_archive_but_allows_return_after_an_aside():
    sbs = [{"text": label} for label in ["plan", "budget", "aside", "return"]]
    all_open = {"sbs": "s1-s4", "closed": False}
    resumed = {"sbs": "s1-s2,s4", "closed": False}
    closed = {"sbs": "s1-s2", "closed": True, "summary": "The plan was agreed."}
    end = {"sbs": "s3-s4", "closed": True, "summary": "The new session ended."}
    answers = [[all_open], [resumed], [resumed], [closed, end], [all_open], [closed, end]]
    backend = FakeBackend([json.dumps({"stretches": rows}) for rows in answers])
    compiler = SemanticCompiler(backend)
    result = compiler.stretches("en", sbs, [], [], [], sbs_breaks=[False, False, True, False])
    assert result["stretches"][0]["sbs"] == [0, 1, 3]
    assert "s3 [TOPIC_BREAK]" in backend.calls[0]
    hard = compiler.stretches("en", sbs, [], [], [], session_starts={2})
    assert [s["sbs"] for s in hard["stretches"]] == [[0, 1], [2, 3]]
    assert "s3 [SESSION_START]" in backend.calls[2]
    archived = compiler.stretches("en", sbs, [], [], [], flush_closed=True)
    assert all(s["summary"] for s in archived["stretches"])
    assert "\nARCHIVE_END " in backend.calls[4]
    assert len(backend.calls) == 6
    assert compiler.backend_calls() == {"step1": 0, "stretch": 6}


def test_singletons_do_not_cross_sessions_or_need_a_summary(tmp_path):
    backend = FakeBackend([step1(("M1-M2", "人谈座位。", {})), step1(("M1-M2", "人谈旅行。", {}))])
    rt = runtime(tmp_path, backend, 2)
    try:
        rt.add(payload("first", "a", 0, "座位。", "好。"))
        rt.add(payload("second", "b", 2, "旅行。", "好。"))
        (current,) = rt.source.threads("u").values()
        assert len(current["members"]) == 1
        saved = rt.core.canonical.get(current["members"][0])
        assert "旅行" in saved.content and len(rt.core.load_all()) == 2
        assert rt.stretch_calls == 0 and len(backend.calls) == 2
    finally:
        rt.close()


def test_sessions_inside_one_window_get_distinct_stretches(tmp_path):
    backend = LiveBackend()
    rt = runtime(tmp_path, backend, 4)
    try:
        rt.add(payload("first", "a", 0, "seats", "booked"))
        rt.add(payload("second", "b", 2, "islands", "mapped"))
        groups = rt.source.threads("u").values()
        assert sorted((len(g["members"]), bool(g["summary"])) for g in groups) == [
            (2, False),
            (2, True),
        ]
        for group in groups:
            assert (
                len(
                    {
                        rt.core.canonical.get(b).provenance.source_refs[0].session_id
                        for b in group["members"]
                    }
                )
                == 1
            )
    finally:
        rt.close()


def test_agent_turn_compression_preserves_reply_at_a_session_boundary(tmp_path):
    output = step1(("M1-M2", "人安排座位，助手确认预订。", {}), ("M3", "助手提供航线。", {}))
    backend = FakeBackend([output])
    rt = runtime(tmp_path, backend, 3)
    try:
        rt.add(payload("first", "a", 0, "座位安排好了吗？", "预订编号 C123。"))
        reply = payload("second", "b", 2, "航线编号 A789。")
        reply["messages"][0]["role"] = "assistant"
        rt.add(reply)
        assert "C123" in backend.calls[0] and "A789" in backend.calls[0]
        refs = {tuple(r.record_id for r in m.provenance.source_refs) for m in rt.core.load_all()}
        assert refs == {("a:0", "a:1"), ("b:0",)}
    finally:
        rt.close()


def test_open_members_carry_through_two_real_runtime_windows(tmp_path):
    first = step1(("M1-M2", "人准备场地。", {}), ("M3-M4", "人确认座位。", {}))
    second = step1(("M1-M2", "人安排快递。", {"break": True}), ("M3-M4", "人确认收件。", {}))
    groups = [
        {"sbs": "o1-o2", "closed": True, "summary": "场地与座位齐备。"},
        {"sbs": "s1-s2", "closed": False},
    ]
    backend = FakeBackend([first, second, json.dumps({"stretches": groups})])
    rt = runtime(tmp_path, backend, 4)
    try:
        rt.add(payload("s", "a", 0, "场地？", "准备好。", "座位？", "已确认。"))
        (opening,) = rt.source.threads("u").values()
        assert rt.stretch_calls == 0 and len(opening["members"]) == 2
        rt.add(payload("s", "b", 4, "换个话题，寄快递。", "已寄。", "收到了。", "好。"))
        final = rt.source.threads("u").values()
        (archived,) = (g for g in final if g["summary"])
        (carried,) = (g for g in final if not g["summary"])
        assert archived["members"] == opening["members"]
        assert len(carried["members"]) == 2
        assert rt.compiler.backend_calls() == {"step1": 2, "stretch": 1}
    finally:
        rt.close()


@pytest.mark.parametrize("hosted", [False, True])
def test_full_window_archive_after_restart_is_idempotent(tmp_path, hosted):
    answer = step1(("M1-M2", "人安排座位。", {}), ("M3-M4", "人安排茶点。", {}))
    rt = runtime(tmp_path, FakeBackend([answer]), 4)
    rt.add(payload("s", "r", 0, "订座。", "好。", "加茶。", "好。"))
    assert not rt.source.pending("u")
    rt.close()
    backend = LiveBackend()
    if hosted:
        host = RuntimeHost(lambda: runtime(tmp_path, backend, 4))
        try:
            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(host.flush, [None, "u"]))
            assert all(r == {"status": "ok", "windows": 0} for r in results)
        finally:
            host.close()
    else:
        rt = runtime(tmp_path, backend, 4)
        try:
            assert rt.flush() == rt.flush("u") == {"status": "ok", "windows": 0}
        finally:
            rt.close()
    rt = runtime(tmp_path, FakeBackend([]), 4)
    try:
        (group,) = rt.source.threads("u").values()
        assert group["summary"] and len(group["members"]) == 2
        assert not rt.source.users_to_flush()
        assert backend.stretch_calls == 1 and backend.windows == []
        assert rt.flush()["windows"] == 0
    finally:
        rt.close()


def test_archive_failure_is_retryable_and_leaves_no_empty_summary_receipt(tmp_path):
    bad = json.dumps({"stretches": [{"sbs": "o1-o2", "closed": False}]})
    good = json.dumps({"stretches": [{"sbs": "o1-o2", "closed": True, "summary": "已安排。"}]})
    first = step1(("M1-M2", "人安排座位。", {}), ("M3-M4", "人安排茶点。", {}))
    rt = runtime(tmp_path, FakeBackend([first, bad, bad, bad, good]), 4)
    try:
        rt.add(payload("s", "r", 0, "订座。", "好。", "加茶。", "好。"))
        with pytest.raises(CompileFailed):
            rt.flush()
        assert rt.source.users_to_flush() == ("u",)
        rt.flush()
        assert not rt.source.users_to_flush()
        assert next(iter(rt.source.threads("u").values()))["summary"] == "已安排。"
    finally:
        rt.close()


def test_idle_tail_compiles_sbs_without_closing_open_stretch(tmp_path):
    first = step1(("M1-M2", "人安排座位。", {}), ("M3-M4", "人确定预算。", {}))
    summary = {"stretches": [{"sbs": "o1-o2", "closed": True, "summary": "已安排座位与预算。"}]}
    backend = FakeBackend([first, json.dumps(summary)])
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 200},
        compile_before_search=False,
        background_compile={"search_wait": 0.2, "idle_tail": 0.05},
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(config, compiler=SemanticCompiler(backend, blocks=True, attempts=3))
    )
    try:
        host.add(payload("s", "req", 0, "订座位。", "好。", "定预算。", "好。"))
        deadline = time.monotonic() + 5
        while host.call(host.runtime.source.pending, "u") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not host.call(host.runtime.source.pending, "u")
        assert len(host.call(host.runtime.core.load_all)) == 2
        assert host.runtime.stretch_calls == 0
        (opening,) = host.call(host.runtime.source.threads, "u").values()
        assert len(opening["members"]) == 2 and not opening["summary"]

        host.flush("u")
        assert host.runtime.stretch_calls == 1
        (closed,) = host.call(host.runtime.source.threads, "u").values()
        assert closed["summary"] == "已安排座位与预算。"
    finally:
        host.close()


def test_repaired_cross_turn_allows_short_filler_but_rejects_missing_clause():
    roles = ["user", "assistant", "user", "assistant", "user", "assistant"]
    texts = [
        "嗯，订座位。",
        "好。",
        "预算两万。",
        "妥。",
        "Sure, cancel the express parcel now please.",
        "Done.",
    ]
    paras = [1, 1, 1, 1, 1, 1]
    required: set[int] = set()
    rejected: set[str] = set()
    mixed = [
        {
            "turns": "M1-M2,M5-M6",
            "text": "人订座并取消快递。",
            "when": "before",
            "status": "confirmed",
        },
        {"turns": "M3-M4", "text": "人谈预算。", "when": "before", "status": "confirmed"},
    ]
    with pytest.raises(ValueError, match="Cross-turn"):
        moves.check_step1_chat(mixed, roles, paras, texts, None, required, rejected_claims=rejected)

    short_gap = [
        {
            "turns": "M1-M2",
            "text": "人安排座位。",
            "from": "订座位",
            "to": "订座位。",
            "when": "before",
            "status": "confirmed",
        },
        {"turns": "M3-M4", "text": "人谈预算。", "when": "before", "status": "confirmed"},
        {
            "turns": "M5-M6",
            "text": "人取消快递。",
            "from": "cancel",
            "to": "please.",
            "when": "before",
            "status": "confirmed",
        },
    ]
    moves.check_step1_chat(short_gap, roles, paras, texts, None, required, rejected_claims=rejected)

    big_gap = [
        short_gap[0],
        short_gap[1],
        {
            "turns": "M5-M6",
            "text": "人取消快递。",
            "from": "Sure,",
            "to": "Sure,",
            "when": "before",
            "status": "confirmed",
        },
    ]
    with pytest.raises(ValueError, match="M5"):
        moves.check_step1_chat(
            big_gap, roles, paras, texts, None, required, rejected_claims=rejected
        )


def test_close_open_stretches_passes_earlier_origin_and_prefetches_embedding(tmp_path):
    w1 = step1(
        ("M1-M2", "人确定旧方案。", {"from": "案一", "to": "定。"}),
        ("M1-M2", "人复核预算。", {"from": "预算", "to": "两万。"}),
        ("M3-M4", "人换话题讨论采购。", {"break": True}),
    )
    w1_stretch = {
        "stretches": [
            {"sbs": "s1-s2", "closed": True, "summary": "前期方案与预算已敲定。"},
            {"sbs": "s3", "closed": False},
        ]
    }
    w2 = step1(("M1-M4", "人落实采购清单。", {}))
    archive_stretch = {
        "stretches": [
            {
                "sbs": "o1-o2",
                "closed": True,
                "summary": "人落实新采购清单。",
                "from": "T1",
            }
        ]
    }
    backend = FakeBackend([w1, json.dumps(w1_stretch), w2, json.dumps(archive_stretch)])
    rt = runtime(tmp_path, backend, 4)
    rt.embedding = FakeEmbedding()
    try:
        rt.add(payload("s", "r1", 0, "案一定。预算两万。", "好。", "谈采购。", "好。"))
        rt.add(payload("s", "r2", 4, "清单呢？", "在列。", "明天发货。", "好。"))
        assert rt.stretch_calls == 1
        rt.flush("u")
        assert rt.stretch_calls == 2
        assert "前期方案与预算已敲定。" in backend.calls[-1]
        assert "人落实新采购清单。" in rt._vectors
        threads = list(rt.source.threads("u").values())
        latest = max(threads, key=lambda g: g["last_seq"])
        assert latest["summary"] == "人落实新采购清单。"
        assert latest["origin"]["thread"].startswith("t:")
    finally:
        rt.close()


def test_parse_stretches_names_offending_consecutive_topic_breaks():
    sbs = [{"text": label} for label in ["a1", "a2", "a3", "t4", "t5"]]
    breaks = [False, False, False, True, True]
    prompt = moves.stretch_prompt("en", sbs, [], [], [], breaks=breaks)
    assert "Each TOPIC_BREAK starts a new topic" in prompt
    assert "s4 [TOPIC_BREAK]" in prompt and "s5 [TOPIC_BREAK]" in prompt

    with pytest.raises(ValueError, match=r"s4, s5"):
        moves.parse_stretches(
            {"stretches": [{"sbs": "s1-s5", "closed": False}]},
            len(sbs),
            0,
            0,
            breaks=breaks,
        )

    omitted = moves.parse_stretches(
        {"stretches": [{"sbs": "s1-s3", "closed": True, "summary": "Discussed A."}]},
        len(sbs),
        0,
        0,
        breaks=breaks,
    )
    assert len(omitted["stretches"]) == 1 and omitted["stretches"][0]["sbs"] == [0, 1, 2]


@pytest.mark.parametrize("hit_anchors", [False, True])
def test_hit_anchors_keeps_raw_hit_sb_ranked_below_sbs(tmp_path, hit_anchors):
    w1 = step1(
        ("M1-M2", "人安排机票。", {}),
        ("M3-M4", "人确认酒店。", {}),
        ("M5-M6", "人核对护照编号。", {}),
    )
    lr_opts = {
        "by_stretch": True,
        "raw_of_sb": "hits",
        "sb_raw": True,
        "raw_under_sb": True,
        "raw_k": 10,
        "sb_k": 10,
        "sbs": 1,
        "hit_anchors": hit_anchors,
        "assistant": "told",
        "marks": False,
    }
    rt = runtime(tmp_path, FakeBackend([w1]), 6, line_read=lr_opts)
    try:
        rt.add(
            payload(
                "s",
                "req",
                0,
                "先订好去上海的机票。",
                "机票已订。",
                "顺便把酒店也订一下。",
                "酒店已订。",
                "护照编号是 PASS-8899，请登记。",
                "已登记。",
            )
        )
        mems = {m.content.split(" [")[0]: m.memory_id for m in rt.core.load_all()}
        flight_id = mems["人安排机票。"]
        hotel_id = mems["人确认酒店。"]
        passport_id = mems["人核对护照编号。"]
        flight_rec = rt.core.canonical.get(flight_id).provenance.source_refs[0].record_id
        passport_rec = rt.core.canonical.get(passport_id).provenance.source_refs[0].record_id

        class FakeRawSearch:
            def search(self, _uid, _q, _limit):
                return [
                    (
                        type(
                            "U", (), {"unit_id": "raw:f", "record_id": flight_rec, "spans": None}
                        )(),
                        0.9,
                    ),
                    (
                        type(
                            "U", (), {"unit_id": "raw:p", "record_id": passport_rec, "spans": None}
                        )(),
                        0.8,
                    ),
                ]

        class FakeSbIndex:
            def retrieval(self):
                class S:
                    def search(self, _q):
                        return [
                            type("C", (), {"memory_id": flight_id})(),
                            type("C", (), {"memory_id": hotel_id})(),
                        ]

                return S()

            def close(self):
                pass

        rt.raw = FakeRawSearch()
        rt.index = FakeSbIndex()
        items = rt.search({"user_id": "u", "query": "PASS-8899"})["data"]
        joined = "\n".join(x["content"] for x in items)
        if hit_anchors:
            assert "PASS-8899" in joined and "人核对护照编号" in joined
        else:
            assert "PASS-8899" not in joined
    finally:
        rt.close()


def test_gated_open_sbs_settle_in_progress_plans_on_breakpoint_and_flush(tmp_path):
    from datetime import UTC, datetime

    from mr_mem_aml.source_store import user_scope

    # Window 1 (skips Step 2: 2 SBs, no break): o1 is an open plan, o2 reports it done
    w1 = "ANALYSIS\nJSON:\n" + json.dumps(
        [
            {
                "turns": "M1-M2",
                "text": "人计划去医院体检。",
                "when": "after",
                "status": "likely",
            },
            {
                "turns": "M3-M4",
                "text": "人反馈医院体检已经全部做完。",
                "when": "before",
                "status": "confirmed",
            },
        ],
        ensure_ascii=False,
    )
    # Window 2 hits a breakpoint -> Step 2 runs and marks o2 as settling N1 (o1)
    w2 = step1(("M1-M2", "人换话题讨论数据库选型。", {"break": True}))
    st_bp = json.dumps(
        {
            "stretches": [
                {"sbs": "o1-o2", "closed": True, "summary": "前因无，人安排并完成医院体检。"},
                {"sbs": "s1", "closed": False, "summary": ""},
            ],
            "settles": {"o2": ["N1"]},
        },
        ensure_ascii=False,
    )
    rt = runtime(tmp_path / "bp", FakeBackend([w1, w2, st_bp]), 4)
    try:
        rt.add(payload("s", "r1", 0, "打算去体检。", "好。", "体检刚做完了。", "收到。"))
        assert rt.stretch_calls == 0
        # Add 4 messages so window size=4 triggers synchronously without flush
        w2_two = step1(
            ("M1-M2", "人换话题讨论数据库选型。", {"break": True}),
            ("M3-M4", "人确认用 PostgreSQL。", {}),
        )
        st_bp2 = json.dumps(
            {
                "stretches": [
                    {"sbs": "o1-o2", "closed": True, "summary": "前因无，人安排并完成医院体检。"},
                    {"sbs": "s1-s2", "closed": False, "summary": ""},
                ],
                "settles": {"o2": ["N1"]},
            },
            ensure_ascii=False,
        )
        rt.compiler.backend._answers[:] = [w2_two, st_bp2]
        rt.add(payload("s", "r2", 4, "聊下数据库。", "好。", "用 PG。", "好。"))
        assert rt.stretch_calls == 1
        mems = {m.content.split(" [")[0]: m.memory_id for m in rt.core.load_all()}
        plan_id = mems["人计划去医院体检。"]
        done_id = mems["人反馈医院体检已经全部做完。"]
        tree = rt.tree_for(user_scope("u"))
        far = datetime(9999, 1, 1, tzinfo=UTC)
        assert tree.tense.confirmed(plan_id, far) is True
        assert tree.tense.settled_by(plan_id, far) == [done_id]
    finally:
        rt.close()

    # Also verify close_open_stretches (explicit flush without a new window) settles IN PROGRESS
    st_flush = json.dumps(
        {
            "stretches": [
                {"sbs": "o1-o2", "closed": True, "summary": "前因无，人安排并完成医院体检。"},
            ],
            "settles": {"o2": ["N1"]},
        },
        ensure_ascii=False,
    )
    rt2 = runtime(tmp_path / "fl", FakeBackend([w1, st_flush]), 4)
    try:
        rt2.add(payload("s", "r1", 0, "打算去体检。", "好。", "体检刚做完了。", "收到。"))
        assert rt2.stretch_calls == 0
        rt2.flush("u")
        assert rt2.stretch_calls == 1
        mems2 = {m.content.split(" [")[0]: m.memory_id for m in rt2.core.load_all()}
        tree2 = rt2.tree_for(user_scope("u"))
        far = datetime(9999, 1, 1, tzinfo=UTC)
        assert tree2.tense.confirmed(mems2["人计划去医院体检。"], far) is True
        assert tree2.tense.settled_by(mems2["人计划去医院体检。"], far) == [
            mems2["人反馈医院体检已经全部做完。"]
        ]
    finally:
        rt2.close()


def test_multi_speaker_interleaved_chat_preserves_peers_and_merges_threads(tmp_path):
    # Reproduces the exact WeChat async interleaving pattern (chat1104 M101-M106):
    # M1 (user, Topic A), M2 (user, Topic B), M3 (peer1 replies A), M4 (user continues A),
    # M5 (peer1 replies B), M6 (peer2 adds to B) — with agent_steps=True & assistant_head=20!
    ans = (
        "ANALYSIS\n"
        "人与小林、老周的聊天。\n"
        "M1：新：换车原因与违约赔偿\n"
        "M2：新：专注感取决于大脑自身状况\n"
        "M4：同 M1\n"
        "JSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1,M3-M4",
                    "text": "人询问换车原因与赔偿，小林说因车主卖车获赔一个月租金。",
                    "when": "before",
                    "status": "confirmed",
                },
                {
                    "turns": "M2,M5-M6",
                    "text": (
                        "人认为是否专注取决于大脑自身状态而非现实境遇，小林与老周认同是大脑投射。"
                    ),
                    "when": "before",
                    "status": "confirmed",
                },
            ],
            ensure_ascii=False,
        )
    )
    st = json.dumps(
        {
            "stretches": [
                {
                    "sbs": "o1-o2",
                    "closed": True,
                    "summary": "前因无，人与小林、老周聊租车换车赔偿与专注心理机制。",
                }
            ],
            "settles": {},
        },
        ensure_ascii=False,
    )
    backend = FakeBackend([ans, st])
    rt = MemoryRuntime(
        RuntimeConfig(
            data_dir=tmp_path,
            compiler={"type": "command", "argv": ["unused"]},
            compile_window={"soft": 6, "hard": 6, "measure": "messages"},
            compile_input={"assistant_head": 20, "agent_steps": True, "blocks": True},
            raw_base=True,
            raw_pieces=True,
            line_read={
                "by_stretch": True,
                "raw_under_sb": True,
                "sb_raw": True,
                "sbs": 4,
                "raw_k": 1,
            },
        ),
        compiler=SemanticCompiler(
            backend, scene="chat", assistant_head=20, agent_steps=True, blocks=True
        ),
    )
    long_peer_msg = (
        "其实就是脑子投射，这句话超过二十个字也不应该被当成AI助手截断掉尾部PEER_FULL_TAIL"
    )
    try:
        res = rt.add(
            {
                "user_id": "u",
                "session_id": "wx",
                "request_id": "wx1",
                "messages": [
                    {
                        "role": "user",
                        "content": "说起来你之前为啥换车来着？",
                        "timestamp": 1793766639000,
                    },
                    {
                        "role": "user",
                        "content": "人能不能专注高度依赖于脑子自身状况而不是外部环境",
                        "timestamp": 1793766657000,
                    },
                    {
                        "role": "participant",
                        "speaker": "小林",
                        "content": "之前车主要卖车，赔了一个月租金",
                        "timestamp": 1793766665000,
                    },
                    {"role": "user", "content": "哦哦，应该要三个月的", "timestamp": 1793766676000},
                    {
                        "role": "assistant",
                        "speaker": "小林",
                        "content": long_peer_msg,
                        "timestamp": 1793766685000,
                    },
                    {
                        "role": "assistant",
                        "speaker": "老周",
                        "content": "确实，生理状态决定归因方向",
                        "timestamp": 1793766695000,
                    },
                ],
            }
        )
        assert res["blocks"] == 2
        # Prompt preserved both consecutive peer messages (M5 & M6) and full peer text!
        step1_prompt = backend.calls[0]
        assert "[M1 " in step1_prompt and " 人] " in step1_prompt
        assert " 小林] " in step1_prompt and " 老周] " in step1_prompt
        assert "PEER_FULL_TAIL" in step1_prompt
        assert "## 多人对话与交错话题补充" in step1_prompt
        rt.flush("u")
        assert rt.compiler.backend_calls() == {"step1": 1, "stretch": 1}
        found = rt.search({"user_id": "u", "query": "脑子投射 生理状态"})["data"]
        joined = "\n".join(x["content"] for x in found)
        assert "小林]" in joined and "老周]" in joined
        assert "专注取决于大脑自身状态" in joined
        assert joined.count("确实，生理状态决定归因方向") == 1
    finally:
        rt.close()


# --- P0: split accumulated o1..on, deferred windows, backfill --------------------------------


def _pairs(n, user="问", reply="好。"):
    out = []
    for i in range(n):
        out += [f"{user}{i}。", reply]
    return out


def _turns(n, offset=0, breaks=(), label="事"):
    return [
        (f"M{2 * i + 1}-M{2 * i + 2}", f"人谈{label}{offset + i}。",
         {"break": True} if i in breaks else {})
        for i in range(n)
    ]


def test_parse_stretches_allows_splitting_accumulated_open_sbs(tmp_path):
    split = {
        "stretches": [
            {"sbs": "o1-o4", "closed": True, "summary": "前因无，人先谈旧事。"},
            {"sbs": "o5-o9,s1-s2", "closed": True, "summary": "前因无，人转谈新事。"},
            {"sbs": "s3-s5", "closed": False},
        ]
    }
    breaks = [False, False, True, False, False]
    got = moves.parse_stretches(split, 5, 0, 0, n_open=9, breaks=breaks)
    assert [s["open_sbs"] for s in got["stretches"]] == [[0, 1, 2, 3], [4, 5, 6, 7, 8], []]
    assert [s["sbs"] for s in got["stretches"]] == [[], [0, 1], [2, 3, 4]]
    assert got["omitted_open"] == []
    with pytest.raises(ValueError, match="include earlier open SB"):
        moves.parse_stretches(
            {"stretches": [
                {"sbs": "s1-s2", "closed": True, "summary": "前因无。"},
                {"sbs": "s3-s5", "closed": False},
            ]},
            5, 0, 0, n_open=9, breaks=breaks,
        )
    with pytest.raises(ValueError, match="close o1-o4"):
        moves.parse_stretches(
            {"stretches": [{"sbs": "o1-o4", "closed": False}, *split["stretches"][1:]]},
            5, 0, 0, n_open=9, breaks=breaks,
        )

    # through the runtime: nine open SBs, then a window that splits them
    first = step1(*_turns(9, label="旧"))
    second = step1(*_turns(9, label="新", breaks={2}))
    runtime_split = {
        "stretches": [*split["stretches"][:2], {"sbs": "s3-s9", "closed": False}]
    }
    backend = FakeBackend([first, second, json.dumps(runtime_split, ensure_ascii=False)])
    rt = runtime(tmp_path, backend, 18)
    try:
        rt.add(payload("s", "a", 0, *_pairs(9)))
        (opening,) = rt.source.threads("u").items()
        open_t, group = opening
        assert len(group["members"]) == 9 and not group["summary"]
        rt.add(payload("s", "b", 18, *_pairs(9, user="答")))
        threads = rt.source.threads("u")
        assert threads[open_t]["members"] == group["members"][:4]
        assert threads[open_t]["summary"] == "前因无，人先谈旧事。"
        moved = f"t:{group['members'][4]}"
        assert threads[moved]["members"][:5] == group["members"][4:]
        assert len(threads[moved]["members"]) == 7
        assert threads[moved]["summary"] == "前因无，人转谈新事。"
        (tail,) = (x for x in threads.values() if not x["summary"])
        assert len(tail["members"]) == 7
    finally:
        rt.close()


def test_stretch_failure_seals_open_stretch_and_never_loops_on_next_add(tmp_path, monkeypatch):
    import mr_mem_aml.runtime as runtime_module

    gate = runtime_module.has_natural_breakpoint
    open_seen: list[int] = []

    def spy_gate(breaks, n_open, **kw):
        open_seen.append(n_open)
        return gate(breaks, n_open, **kw)

    monkeypatch.setattr(runtime_module, "has_natural_breakpoint", spy_gate)
    first = step1(*_turns(2, label="旧"))
    w64 = step1(*_turns(2, label="中", breaks={0}))
    w65 = step1(*_turns(2, label="后"))
    w66 = step1(*_turns(2, label="末"))
    backend = FakeBackend([first, w64, "not json", "still not json", "nope", w65, w66])
    rt = runtime(tmp_path, backend, 4)
    try:
        rt.add(payload("s", "r1", 0, *_pairs(2)))
        (open_t,) = rt.source.threads("u")
        rt.add(payload("s", "r64", 4, *_pairs(2, user="中")))
        assert rt.compiler.backend_calls() == {"step1": 2, "stretch": 3}
        (deferred,) = rt.source.deferred_windows("u")
        placement = deferred[4]["placement"]
        assert placement["degraded_stretch"] and placement["links"] == "step1"
        assert len(rt.core.load_all()) == 4  # step 1's SBs kept
        sealed = rt.source.threads("u")[open_t]
        assert sealed["summary"].startswith("[degraded] ")
        assert not rt.source.users_to_flush()  # nothing left open behind it

        rt.add(payload("s", "r65", 8, *_pairs(2, user="后")))
        assert open_seen[-1] == 0  # w65 inherits no o1..on from the failed window
        rt.add(payload("s", "r66", 12, *_pairs(2, user="末")))
        assert open_seen[-1] == 2  # only w65's own open stretch
        # w64 was never asked again
        assert rt.compiler.backend_calls() == {"step1": 4, "stretch": 3}
        assert len(rt.source.deferred_windows("u")) == 1
    finally:
        rt.close()


def test_backfill_recompiles_deferred_window_without_future_leak(tmp_path):
    w1 = step1(*_turns(2, label="甲"))
    w3 = step1(*_turns(2, label="丙"))
    refusal = "抱歉，我无法协助处理这个请求。"
    rt = runtime(tmp_path, FakeBackend([w1, refusal, w3]), 4)
    try:
        rt.add(payload("s", "r1", 0, *_pairs(2)))
        rt.add(payload("s", "r2", 4, *_pairs(2, user="乙")))
        rt.add(payload("s", "r3", 8, *_pairs(2, user="丙")))
        (deferred,) = rt.source.deferred_windows("u")
        assert "refused" in deferred[4]["deferred_reason"]
        assert rt.compiler.backend_calls()["step1"] == 3  # the refusal was not retried
        future = {
            m.memory_id for m in rt.core.load_all()
            if m.provenance.source_refs[0].record_id.startswith("r3:")
        }
        assert len(future) == 2
    finally:
        rt.close()

    w2 = step1(*_turns(2, label="乙"))
    w2_stretch = {"stretches": [{"sbs": "s1-s2", "closed": True, "summary": "前因无，人谈乙事。"}]}
    good = SemanticCompiler(
        FakeBackend([w2, json.dumps(w2_stretch, ensure_ascii=False)]), blocks=True, attempts=3
    )
    rt = runtime(tmp_path, FakeBackend([]), 4)
    seen_pool, seen_nodes = [], []
    link_pool, earlier = rt._link_pool, rt._earlier_candidates

    def spy_pool(*a, **k):
        out = link_pool(*a, **k)
        seen_pool.append(set(out["pool"]))
        return out

    def spy_earlier(*a, **k):
        out = yield from earlier(*a, **k)
        seen_nodes.append((set(out[1]), {m for x in out[2].values() for m in x["members"]}))
        return out

    rt._link_pool, rt._earlier_candidates = spy_pool, spy_earlier
    try:
        assert rt.backfill(compiler=good) == {
            "status": "ok", "done": [deferred[0]], "deferred": []
        }
        assert seen_pool and seen_nodes
        assert not any(future & pool for pool in seen_pool)
        assert not any(future & (nodes | members) for nodes, members in seen_nodes)
        assert rt.source.window(deferred[0])[0] == "done"
        assert any(x["summary"] == "前因无，人谈乙事。" for x in rt.source.threads("u").values())
    finally:
        rt.close()
    host = RuntimeHost(lambda: runtime(tmp_path, FakeBackend([]), 4))
    try:
        assert host.health()["windows_deferred"] == 0
    finally:
        host.close()


# --- P1: episodes compiled side by side, no tail across a session boundary ------------------


class _ConcurrentBackend:
    """Answers step 1 and step 2 by prompt, sleeping in each call, and counts how many calls
    are in flight at once."""

    def __init__(self, delay: float = 0.15) -> None:
        import re
        import threading

        self._re = re
        self._lock = threading.Lock()
        self.delay, self.active, self.peak, self.calls = delay, 0, 0, 0

    def complete(self, prompt: str) -> str:
        with self._lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(self.delay)
            if "SBS" in prompt and "stretches" in prompt:
                summary = "前因无，人谈一事。"
                return json.dumps(
                    {"stretches": [{"sbs": "s1-s2", "closed": True, "summary": summary}]},
                    ensure_ascii=False,
                )
            topics = self._re.findall(r"人\] (会话\d+)", prompt)
            topic = topics[-1] if topics else "会话"
            return step1(("M1-M2", f"人谈{topic}甲。", {}), ("M3-M4", f"人谈{topic}乙。", {}))
        finally:
            with self._lock:
                self.active -= 1


def test_single_user_multi_session_parallel_windows(tmp_path):
    backend = _ConcurrentBackend()
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 100, "measure": "messages"},
        compile_concurrency=4,
        raw_base=True,
        raw_pieces=True,
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(config, compiler=SemanticCompiler(backend, blocks=True, attempts=3))
    )
    try:
        for k in range(8):
            said = (f"会话{k}问一。", "好。", f"会话{k}问二。", "好。")
            assert host.add(payload(f"s{k}", f"r{k}", 10 * k, *said))["blocks"] == 0
        assert host.flush("u")["windows"] == 8
        assert backend.peak == 1  # single user's episodes compile strictly serially in time order
        assert backend.calls == 16  # one step 1 and one step 2 per episode
        rt = host.runtime
        with rt.source._lock:
            rows = rt.source._conn.execute(
                "SELECT window_id, first_seq, last_seq, compiled, status FROM windows"
            ).fetchall()
        assert len(rows) == 8
        for _, first, last, compiled, status in rows:
            data = json.loads(compiled)
            assert status == "done" and data["tail"] is False and data["archive"] is True
            sessions = {m.session_id for m in rt.source.messages_between("u", first, last)}
            assert len(sessions) == 1  # no window takes in another session's messages
        threads = rt.source.threads("u")
        assert len(threads) == 8 and all(x["summary"] for x in threads.values())
        for x in threads.values():  # no stretch crosses a session
            members = [host.call(rt.core.canonical.get, b) for b in x["members"]]
            assert len({m.provenance.source_refs[0].session_id for m in members}) == 1
        assert not rt.source.pending("u")
    finally:
        host.close()


def test_window_ending_at_session_change_keeps_no_tail(tmp_path):
    first = step1(("M1-M2", "人谈甲。", {}), ("M3-M4", "人谈乙。", {}))
    close = {"stretches": [{"sbs": "s1-s2", "closed": True, "summary": "前因无，人谈甲乙。"}]}
    backend = FakeBackend([first, json.dumps(close, ensure_ascii=False)])
    rt = MemoryRuntime(
        RuntimeConfig(
            data_dir=tmp_path,
            compiler={"type": "command", "argv": ["unused"]},
            compile_window={"soft": 4, "hard": 8, "measure": "messages"},
            raw_base=True,
            raw_pieces=True,
        ),
        compiler=SemanticCompiler(backend, blocks=True, attempts=3),
    )
    try:
        rt.add(payload("a", "ra", 0, "甲？", "好。", "乙？", "好。"))
        assert rt.compiler.backend_calls() == {"step1": 0, "stretch": 0}
        rt.add(payload("b", "rb", 10, "丙？", "好。", "丁？", "好。"))
        # the session-a window closes its episode: no tail held, its stretch closed here
        assert rt.compiler.backend_calls() == {"step1": 1, "stretch": 1}
        first_seq = rt.source.seqs_between("u", 0, 2**62)[0]
        status, data = rt.source.window(f"u:w{first_seq}")
        assert status == "done" and data["tail"] is False and data["archive"] is True
        assert data["kept"] == 4
        (group,) = rt.source.threads("u").values()
        assert group["summary"] == "前因无，人谈甲乙。"
        assert len(rt.source.pending("u")) == 4  # session b waits for its own window
    finally:
        rt.close()


def test_command_timeouts_are_transient_never_deferred(tmp_path):
    import sys

    from mr_mem_aml.compiler import CommandBackend, CompileError, CompileTransportError

    slow = CommandBackend([sys.executable, "-c", "import time; time.sleep(5)"],
                          timeout=0.5, attempts=1)
    with pytest.raises(CompileTransportError):
        slow.complete("x")
    # the relay's own timeout: it exits non-zero saying so
    said = "codex relay (m/low) failed: timeout after 600s"
    relay = CommandBackend(
        [sys.executable, "-c", f"import sys; sys.exit({said!r})"],
        attempts=1,
    )
    with pytest.raises(CompileTransportError):
        relay.complete("x")
    broken = CommandBackend([sys.executable, "-c", "import sys; sys.exit('unknown flag --x')"],
                            attempts=1)
    with pytest.raises(CompileError) as caught:
        broken.complete("x")
    assert not isinstance(caught.value, CompileTransportError)

    class Busy:
        def complete(self, prompt):
            raise CompileTransportError("compiler command failed: timeout")

    from mr_mem_aml.runtime import CompileTransient

    rt = runtime(tmp_path, Busy(), 2)
    try:
        with pytest.raises(CompileTransient):
            rt.add(payload("s", "r", 0, "订座。", "好。"))
        assert not rt.source.deferred_windows("u")  # not taken for a bad window
        assert rt.source.pending("u")  # still waiting for the retry
    finally:
        rt.close()


def test_episode_wave_starts_oldest_first(tmp_path):
    backend = _ConcurrentBackend(delay=0.01)
    started: list[str] = []
    answer = backend.complete

    def recording(prompt):
        if not ("SBS" in prompt and "stretches" in prompt):
            started.append(backend._re.findall(r"人\] (会话\d+)", prompt)[-1])
        return answer(prompt)

    backend.complete = recording
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 100, "measure": "messages"},
        compile_concurrency=1,
        raw_base=True,
        raw_pieces=True,
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(config, compiler=SemanticCompiler(backend, blocks=True, attempts=3))
    )
    try:
        for k in range(5):
            said = (f"会话{k}问一。", "好。", f"会话{k}问二。", "好。")
            host.add(payload(f"s{k}", f"r{k}", 10 * k, *said))
        assert host.flush("u")["windows"] == 5
        assert started == [f"会话{k}" for k in range(5)]
    finally:
        host.close()


def test_single_newline_split_offsets_and_ask_json_accumulates_distinct_retry_errors(
    tmp_path, monkeypatch
):
    from mr_mem_aml.embedding import OpenAICompatibleEmbedding, _ssl_context
    from mr_mem_aml.raw_arm import RAW_PART_CHARS, reply_parts

    # 1. Single-newline long message splitting keeps exact piece_spans and _read_blocks parity
    lines = [
        f"第{i}项排期核对：确认下游服务灰度切流比例与监控告警阈值，"
        f"回滚开关核心结论数值 {100 + i}。"
        for i in range(1, 18)
    ]
    long_single = "\n".join(lines)
    assert len(long_single) >= 700 and "\n\n" not in long_single
    paras = moves.paragraphs(long_single)
    assert len(paras) >= 2
    spans = moves.piece_spans(long_single)
    assert len(spans) == len(paras)
    for (s, e), p in zip(spans, paras, strict=True):
        assert long_single[s:e] == p

    parts = reply_parts(long_single, [(0, len(long_single))])
    assert len(parts) >= 2
    assert sum(e - b for b, e in parts[0]) >= RAW_PART_CHARS

    comp_blocks = SemanticCompiler(FakeBackend([]), assistant_head=220, blocks=True)
    short = comp_blocks._read_blocks(long_single)
    assert len(moves.paragraphs(short)) == len(paras)
    assert "117" in short  # tail value preserved

    # 2. _ask_json retains BOTH 1st (Cross-turn SB) and 2nd (reused claim) errors on 3rd attempt
    mixed = "人订座并顺带取消快递包裹。"
    seats = ("M1-M2", "人安排座位。", {})
    budget = ("M3-M4", "人沿用旧茶点预算。", {})
    parcel = ("M5-M6", "人要求取消快递。", {})
    backend = FakeBackend(
        [
            step1(("M1-M2,M5-M6", mixed, {}), budget),
            step1(("M1-M2", mixed, {}), budget, parcel),
            step1(seats, budget, parcel),
        ]
    )
    rt = runtime(tmp_path, backend, 6)
    try:
        res = rt.add(
            payload(
                "s",
                "req_retry",
                0,
                "订座位。",
                "已订。",
                "茶点沿用旧预算。",
                "好。",
                "请取消快递。",
                "已取消。",
            )
        )
        assert res["blocks"] == 3
        assert len(backend.calls) == 3
        third_prompt = backend.calls[2]
        assert "previous output was invalid" in third_prompt
        assert "Cross-turn SB" in third_prompt
        assert "Earlier mixed SB text was reused." in third_prompt
        assert mixed in third_prompt
    finally:
        rt.close()

    # 3. _ssl_context & OpenAICompatibleEmbedding EMBEDDING_API_KEY / DashScope / OpenAI fallback
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dash-auto")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-auto")
    dash_emb = OpenAICompatibleEmbedding(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="text-embedding-v3",
        dimension=1024,
    )
    assert dash_emb.api_key_env == "DASHSCOPE_API_KEY"
    oa_emb = OpenAICompatibleEmbedding(
        base_url="https://api.openai.com/v1",
        model="text-embedding-3-small",
        dimension=1536,
    )
    assert oa_emb.api_key_env == "OPENAI_API_KEY"
    # EMBEDDING_API_KEY takes priority over OPENAI_API_KEY / DASHSCOPE_API_KEY
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-embed-priority")
    prio_emb = OpenAICompatibleEmbedding(
        base_url="https://api.openai.com/v1",
        model="text-embedding-3-small",
        dimension=1536,
    )
    assert prio_emb.api_key_env == "EMBEDDING_API_KEY"
    # Local keyless endpoint stays None without error when no env vars are set
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    local_emb = OpenAICompatibleEmbedding(
        base_url="http://127.0.0.1:11434/v1",
        model="bge-m3",
        dimension=1024,
    )
    assert local_emb.api_key_env is None
    monkeypatch.setenv("SSL_CERT_FILE", "/custom/ca.pem")
    assert _ssl_context() is None
