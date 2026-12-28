"""Regression tests for MR-Mem v0.4.4 co-located span forgotten-entity redaction."""

from __future__ import annotations

from pathlib import Path

from mr_mem_aml.truespan.colocated_redaction import build_colocated_span_redactor
from mr_mem_aml.truespan.service import TrueSpanV41Service


def test_colocated_user_and_assistant_spans_mask_forgotten_entity_preserve_sibling(
    tmp_path: Path,
) -> None:
    """Forgetting one of two co-located entities masks only the forgotten phrase in readout."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "colocated_redaction.sqlite",
        compile_profile="work",
    )
    try:
        # Seed a single turn containing two distinct entities plus an assistant confirmation echo.
        r_seed = svc.add(
            {
                "request_id": "seed-dual",
                "session_id": "s_coloc",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T09:00:00Z",
                        "content": (
                            "临时记录两条：备用租房小区名叫翠竹苑东区，"
                            "草拟的新活动口号叫疾风计划。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T09:00:05Z",
                        "content": "已暂存翠竹苑东区与旧活动口号疾风计划。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "备用租房备忘记录为翠竹苑东区",
                            "facets": ["临时备忘"],
                        },
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": "草拟活动口号备忘记录为疾风计划",
                            "facets": ["临时备忘"],
                        },
                    ],
                },
            }
        )
        assert r_seed["status"] == "committed"
        n_forget, n_keep = r_seed["touched_ids"][0], r_seed["touched_ids"][1]

        # Forget only the first entity; the shared spans stay unsealed because n_keep is active.
        r_fgt = svc.add(
            {
                "request_id": "forget-first",
                "session_id": "s_fgt",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-02T10:00:00Z",
                        "content": "把之前备忘的备用租房小区翠竹苑东区作废删掉，彻底忘掉。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-02T10:00:05Z",
                        "content": "好的，已将备用租房小区记录彻底删除。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": [n_forget],
                            "text": "按指令彻底遗忘备用租房小区记录",
                        }
                    ],
                },
            }
        )
        assert r_fgt["status"] == "committed"

        # Query the forgotten entity: zero verbatim leakage in spans or active summaries.
        q_fgt = svc.search(
            {
                "query": "之前备忘的备用租房小区叫什么",
                "preset": "v4.1_interactive",
                "include_spans": True,
            }
        )
        for sp in q_fgt["spans"]:
            assert "翠竹苑东区" not in sp["full_text"]
        for sb in q_fgt["summaries"]:
            if not sb.get("updated_by"):
                assert "翠竹苑东区" not in sb["text"]

        # Query the surviving active sibling: sibling text stays intact and forgotten phrase masked.
        q_keep = svc.search(
            {
                "query": "草拟的活动口号叫什么",
                "preset": "v4.1_interactive",
                "include_spans": True,
            }
        )
        combined_spans = "\n".join(sp["full_text"] for sp in q_keep["spans"])
        assert "疾风计划" in combined_spans
        assert "翠竹苑东区" not in combined_spans
        assert "[REDACTED]" in combined_spans

        # Verify raw underlying store span text was not mutated in-place (segmenter invariant).
        raw_texts = [sp.full_text for sp in svc.runtime.store.spans if sp.session_id == "s_coloc"]
        assert any("翠竹苑东区" in t and "疾风计划" in t for t in raw_texts)
        assert svc.runtime.store.block_by_id[n_keep].lifecycle == "active"
    finally:
        svc.close()


def test_colocated_ascii_identifier_boundary_preserves_superstring_sibling(
    tmp_path: Path,
) -> None:
    """Forgotten ASCII identifier api_v1 must not corrupt active sibling api_v10."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "ascii_boundary.sqlite",
        compile_profile="work",
    )
    try:
        # Before any forgets exists, redactor returns identity accessor with zero redaction.
        r_seed = svc.add(
            {
                "request_id": "seed-api",
                "session_id": "s_api",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-03T09:00:00Z",
                        "content": "临时记下旧接口标识 api_v1 以及保留的新接口标识 api_v10。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "旧接口标识备忘为 api_v1",
                        },
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "保留的新接口标识记录为 api_v10",
                            "standing": True,
                        },
                    ],
                },
            }
        )
        red_before = build_colocated_span_redactor(svc.runtime.store)
        sp0 = svc.runtime.store.spans[0]
        assert red_before(sp0) == sp0.full_text

        n_old = r_seed["touched_ids"][0]
        svc.add(
            {
                "request_id": "fgt-api-v1",
                "session_id": "s_api_fgt",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-04T09:00:00Z",
                        "content": "把旧接口标识 api_v1 彻底遗忘删掉。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": [n_old],
                            "text": "彻底遗忘旧接口标识 api_v1",
                        }
                    ],
                },
            }
        )

        res = svc.search(
            {
                "query": "保留的新接口标识是什么",
                "preset": "v4.1_interactive",
                "include_spans": True,
                "include_standing": True,
            }
        )
        spans_text = "\n".join(sp["full_text"] for sp in res["spans"])
        assert "api_v10" in spans_text
        assert "api_v1 " not in spans_text
        assert "[REDACTED]" in spans_text
        for st in res.get("standing_blocks") or []:
            for qsp in st.get("spans") or []:
                assert "api_v10" in qsp["full_text"]
                assert "api_v1 " not in qsp["full_text"]
    finally:
        svc.close()


def test_english_prose_not_over_redacted_while_proper_noun_and_tech_id_masked(
    tmp_path: Path,
) -> None:
    """Regression for PM2-32K bug: common English words/substrings (drums, you, but, practice,
    his, school, tion, ing) must NEVER be replaced with [REDACTED], while co-located forgotten
    English proper-noun phrases and technical identifiers are still masked cleanly.
    """
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "en_prose_redaction.sqlite",
        compile_profile="work",
    )
    try:
        r_seed = svc.add(
            {
                "request_id": "seed-en-dual",
                "session_id": "s_en",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-05T09:00:00Z",
                        "content": (
                            "A shy teenager who excels in playing the drums after school "
                            "practice, but can elaborate when confident. Backup venue is "
                            "Emerald Bamboo Court (code secret_token_99) while active venue "
                            "stays Gale Force Hall."
                        ),
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-05T09:00:05Z",
                        "content": (
                            "Would you like me to keep Gale Force Hall and forget Emerald "
                            "Bamboo Court (secret_token_99) while noting your drums practice "
                            "after school?"
                        ),
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": (
                                "User asked to note backup venue Emerald Bamboo Court with "
                                "secret_token_99 after school drums practice but before dinner."
                            ),
                        },
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": (
                                "User is a teenage drummer whose active venue stays "
                                "Gale Force Hall."
                            ),
                            "standing": True,
                        },
                    ],
                },
            }
        )
        assert r_seed["status"] == "committed"
        n_forget = r_seed["touched_ids"][0]

        svc.add(
            {
                "request_id": "fgt-en-venue",
                "session_id": "s_en_fgt",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-06T09:00:00Z",
                        "content": (
                            "Please forget backup venue Emerald Bamboo Court and secret_token_99."
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": [n_forget],
                            "text": "Forget Emerald Bamboo Court and secret_token_99.",
                        }
                    ],
                },
            }
        )

        redactor = build_colocated_span_redactor(svc.runtime.store)
        en_spans = [sp for sp in svc.runtime.store.spans if sp.session_id == "s_en"]
        assert len(en_spans) >= 2
        combined = "\n".join(redactor(sp) for sp in en_spans)

        # Forgotten English proper noun & technical identifier MUST be masked
        assert "Emerald Bamboo Court" not in combined
        assert "secret_token_99" not in combined
        assert "[REDACTED]" in combined

        # Active sibling proper noun & ordinary English words MUST remain intact
        assert "Gale Force Hall" in combined
        for word in ("drums", "practice", "school", "but", "you", "Would", "playing"):
            assert word in combined, f"Ordinary English word {word!r} was wrongly redacted!"
    finally:
        svc.close()
