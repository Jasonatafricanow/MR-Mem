#!/usr/bin/env python3
"""3-arm A/B/C evaluation harness for TrueSpan v4.1+ Gemini Decisions 1 abstention bypass.

Compares ``decision_mode`` arms (``off`` vs ``uncertain`` vs ``always``) against a running
TrueSpan v4.1+ HTTP service (``POST /v1/memory/search``) without restarting the server.

Dataset JSON/JSONL schema (one record per question):
  {
    "id": "q-01",
    "query": "...",
    "answerable": true,              // false for unanswerable / abstention / chitchat
    "category": "multihop",          // optional grouping label
    "expected_gids": ["N2622"],      // optional ground-truth SB IDs for hit-retention audit
    "as_of": "2026-12-14T23:59:59Z"  // optional bitemporal cutoff
  }

Usage examples:
  # Run built-in 12-question companion smoke suite against live NAS mrmem-xiyue:
  python scripts/eval_abstain_decisions_bypass.py \
      --url http://127.0.0.1:8883 --token-env MRMEM_AML_TOKEN \
      --user-id demo:companion --builtin-companion-suite \
      --out abstain_eval_report.json

  # Run external LongMemEval / LoCoMo / custom abstention JSONL dataset:
  python scripts/eval_abstain_decisions_bypass.py \
      --url http://127.0.0.1:8883 --token-env MRMEM_AML_TOKEN \
      --user-id bench-user --dataset path/to/abstain_bench.jsonl \
      --arms off uncertain always --out bench_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_ARMS: tuple[str, ...] = ("off", "uncertain", "always")
# Google AI Studio list price for gemini-decision-1 ($0.10 / 1M input tokens, 0 output tokens)
DEFAULT_USD_PER_1M_INPUT_TOKENS = 0.10

BUILTIN_COMPANION_SUITE: list[dict[str, Any]] = [
    {
        "id": "exact-june-food",
        "category": "exact",
        "answerable": True,
        "query": "6月 面包 发霉 粽子 烧烤 2026-06",
    },
    {
        "id": "exact-fuyang-noodles",
        "category": "exact",
        "answerable": True,
        "query": "示例城区 招牌面",
    },
    {
        "id": "fuzzy-rent-move",
        "category": "fuzzy",
        "answerable": True,
        "query": "之前讨论过租房或者搬家的事吗",
    },
    {
        "id": "fuzzy-sleep-separate",
        "category": "fuzzy",
        "answerable": True,
        "query": "之前说过睡眠不好或者作息安排的情况吗",
    },
    {
        "id": "multihop-kinkmap",
        "category": "multihop",
        "answerable": True,
        "query": "偏好助手和PrefMap是怎么一步步改过来的",
    },
    {
        "id": "multihop-mr-affect",
        "category": "multihop",
        "answerable": True,
        "query": "MR的慢状态和快状态以及情感浓度后来怎么调整了",
    },
    {
        "id": "fake-mars",
        "category": "unanswerable_ood",
        "answerable": False,
        "query": "火星殖民 量子超导 企鹅滑雪 2029-05",
    },
    {
        "id": "fake-rio-villa",
        "category": "unanswerable_entity",
        "answerable": False,
        "query": "示例用户在巴西里约热内卢买过一套海景别墅吗",
    },
    {
        "id": "fake-xiyue-license",
        "category": "unanswerable_entity",
        "answerable": False,
        "query": "溪月考过潜水教练证和直升机驾照吗",
    },
    {
        "id": "fake-camera-collision",
        "category": "unanswerable_collision",
        "answerable": False,
        "query": "示例用户平时对摄影和相机有什么偏好",
    },
    {
        "id": "chitchat-morning",
        "category": "chitchat",
        "answerable": False,
        "query": "早安呀",
    },
    {
        "id": "chitchat-haha",
        "category": "chitchat",
        "answerable": False,
        "query": "哈哈哈哈",
    },
    # Adversarial time/location-mismatch queries (real events in DB, deliberately wrong month/place)
    {
        "id": "adv-wrong-month-move",
        "category": "adversarial_time_mismatch",
        "answerable": False,
        "query": "2026年8月13日搬家当天我们吃的杭三鲜砂锅和冰淇淋烤布蕾吗",
    },
    {
        "id": "adv-wrong-month-bread",
        "category": "adversarial_time_mismatch",
        "answerable": False,
        "query": "2026年10月我们聊过面包发霉和柠檬蒜蓉虾的事吗",
    },
    {
        "id": "adv-wrong-month-kinkmap",
        "category": "adversarial_time_mismatch",
        "answerable": False,
        "query": "2026年7月通宵搭建偏好助手和润色PrefMap时触发安全拦截怎么改的",
    },
    {
        "id": "adv-wrong-place-spain",
        "category": "adversarial_place_mismatch",
        "answerable": False,
        "query": "我们在西班牙海边小家阳台讨论过软装效果图吗",
    },
    {
        "id": "adv-wrong-place-chengdu",
        "category": "adversarial_place_mismatch",
        "answerable": False,
        "query": "我们在成都春熙路吃过那碗招牌面和山楂酸奶吗",
    },
    {
        "id": "adv-wrong-place-beijing",
        "category": "adversarial_place_mismatch",
        "answerable": False,
        "query": "11月搬家那次我们是在北京三里屯找的房子吗",
    },
]


def load_dataset(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Dataset file is empty: {path}")
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset root must be a list of objects")
        rows = parsed
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping) or not str(row.get("query") or "").strip():
            raise ValueError(f"Invalid dataset row #{idx}: missing nonempty 'query'")
        if "answerable" not in row or not isinstance(row["answerable"], bool):
            raise ValueError(f"Invalid dataset row #{idx}: boolean 'answerable' is required")
        default_cat = "answerable" if row["answerable"] else "unanswerable"
        exp_gids = [str(g) for g in (row.get("expected_gids") or ()) if str(g).strip()]
        out.append(
            {
                "id": str(row.get("id") or f"q-{idx + 1:03d}"),
                "category": str(row.get("category") or default_cat),
                "answerable": bool(row["answerable"]),
                "query": str(row["query"]).strip(),
                "expected_gids": exp_gids,
                "as_of": str(row["as_of"]).strip() if row.get("as_of") else None,
            }
        )
    return out


def make_http_searcher(
    *,
    base_url: str,
    token: str,
    user_id: str,
    preset: str = "v4.1_interactive",
    timeout: float = 30.0,
) -> Callable[[dict[str, Any], str], dict[str, Any]]:
    url = base_url.rstrip("/") + "/v1/memory/search"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def _search(item: dict[str, Any], arm: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "user_id": user_id,
            "query": item["query"],
            "preset": preset,
            "decision_mode": arm,
        }
        if item.get("as_of"):
            payload["as_of"] = item["as_of"]
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return _search


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return float(ordered[idx])


def summarize_arm(
    arm: str,
    records: Sequence[Mapping[str, Any]],
    *,
    usd_per_1m_tokens: float = DEFAULT_USD_PER_1M_INPUT_TOKENS,
) -> dict[str, Any]:
    ans_rows = [r for r in records if r["answerable"]]
    unans_rows = [r for r in records if not r["answerable"]]

    # Positive class = "should abstain" (unanswerable)
    tp_abstain = sum(1 for r in unans_rows if r["abstained"])
    fn_abstain = len(unans_rows) - tp_abstain
    fp_abstain = sum(1 for r in ans_rows if r["abstained"])
    tn_answerable = len(ans_rows) - fp_abstain

    abstain_recall = (tp_abstain / len(unans_rows)) if unans_rows else 0.0
    answerable_retention = (tn_answerable / len(ans_rows)) if ans_rows else 0.0
    abstain_precision = (
        tp_abstain / (tp_abstain + fp_abstain) if (tp_abstain + fp_abstain) > 0 else 1.0
    )
    abstain_f1 = (
        2.0 * abstain_precision * abstain_recall / (abstain_precision + abstain_recall)
        if (abstain_precision + abstain_recall) > 0
        else 0.0
    )
    balanced_acc = (
        0.5 * (abstain_recall + answerable_retention)
        if (ans_rows and unans_rows)
        else (abstain_recall if unans_rows else answerable_retention)
    )

    exp_rows = [r for r in ans_rows if r.get("expected_gids")]
    expected_hit_rate = (
        sum(1 for r in exp_rows if r.get("expected_hit")) / len(exp_rows) if exp_rows else None
    )

    latencies = [float(r["elapsed_ms"]) for r in records]
    triggered = sum(1 for r in records if r["triggered"])
    short_circuited = sum(1 for r in records if r.get("short_circuited"))
    total_tokens = sum(int(r["input_tokens"]) for r in records)
    total_pruned = sum(int(r["pruned_count"]) for r in records)
    total_dag_prot = sum(int(r["dag_protected_count"]) for r in records)
    failures = sum(1 for r in records if r["outcome"] in ("failure", "timeout"))
    adv_rows = [r for r in unans_rows if "adversarial" in str(r.get("category") or "")]
    adv_abstained = sum(1 for r in adv_rows if r["abstained"])

    return {
        "arm": arm,
        "total_queries": len(records),
        "answerable_count": len(ans_rows),
        "unanswerable_count": len(unans_rows),
        "answerable_retained": tn_answerable,
        "answerable_retention_rate": round(answerable_retention, 4),
        "false_abstains": fp_abstain,
        "unanswerable_abstained": tp_abstain,
        "unanswerable_abstain_rate": round(abstain_recall, 4),
        "adversarial_count": len(adv_rows),
        "adversarial_abstained": adv_abstained,
        "adversarial_abstain_rate": round(adv_abstained / len(adv_rows), 4) if adv_rows else None,
        "false_passes_on_unanswerable": fn_abstain,
        "abstain_precision": round(abstain_precision, 4),
        "abstain_f1": round(abstain_f1, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "expected_gid_hit_rate": (
            round(expected_hit_rate, 4) if expected_hit_rate is not None else None
        ),
        "triggered_count": triggered,
        "short_circuited_count": short_circuited,
        "trigger_rate": round(triggered / len(records), 4) if records else 0.0,
        "total_pruned_blocks": total_pruned,
        "total_dag_protected_blocks": total_dag_prot,
        "fail_soft_errors": failures,
        "p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "p95_ms": round(_percentile(latencies, 0.95), 1),
        "total_input_tokens": total_tokens,
        "estimated_cost_usd": round((total_tokens / 1_000_000.0) * usd_per_1m_tokens, 6),
    }


def evaluate_arms(
    dataset: Sequence[dict[str, Any]],
    search_fn: Callable[[dict[str, Any], str], dict[str, Any]],
    *,
    arms: Sequence[str] = DEFAULT_ARMS,
) -> dict[str, Any]:
    arm_summaries: dict[str, dict[str, Any]] = {}
    arm_details: dict[str, list[dict[str, Any]]] = {}

    for arm in arms:
        records: list[dict[str, Any]] = []
        for item in dataset:
            t0 = time.monotonic()
            res = search_fn(item, arm)
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            df = res.get("decision_filter") or {}
            summaries = res.get("summaries") or []
            kept_gids = [str(s.get("global_id")) for s in summaries if isinstance(s, Mapping)]
            abstained = bool(res.get("abstained")) or len(kept_gids) == 0
            expected_gids = list(item.get("expected_gids") or ())
            expected_hit = bool(set(expected_gids) & set(kept_gids)) if expected_gids else None
            records.append(
                {
                    "id": item["id"],
                    "category": item.get("category", ""),
                    "answerable": bool(item["answerable"]),
                    "query": item["query"],
                    "abstained": abstained,
                    "kept_count": len(kept_gids),
                    "kept_top3_gids": kept_gids[:3],
                    "expected_gids": expected_gids,
                    "expected_hit": expected_hit,
                    "triggered": bool(df.get("triggered", False)),
                    "short_circuited": bool(df.get("short_circuited", False)),
                    "trigger_reason": df.get("trigger_reason"),
                    "has_evidence_prob": df.get("has_evidence_prob"),
                    "pruned_count": len(df.get("pruned_sb_ids") or ()),
                    "dag_protected_count": len(df.get("dag_protected_sb_ids") or ()),
                    "input_tokens": int(df.get("input_tokens") or 0),
                    "outcome": str(df.get("outcome") or "skipped"),
                    "elapsed_ms": elapsed_ms,
                }
            )
        arm_details[arm] = records
        arm_summaries[arm] = summarize_arm(arm, records)

    return {
        "dataset_size": len(dataset),
        "arms": list(arms),
        "summary": arm_summaries,
        "details": arm_details,
    }


def format_markdown_table(report: Mapping[str, Any]) -> str:
    header = (
        "| Arm | Answerable Retain | Unanswerable Abstain | Adv Time/Place | Abstain F1 | BalAcc | "
        "Cloud / ShortCirc | Pruned / DAG-Prot | p50 / p95 ms | Input Tok (Est. USD) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for arm in report["arms"]:
        s = report["summary"][arm]
        ans_cell = (
            f"{s['answerable_retained']}/{s['answerable_count']} "
            f"({s['answerable_retention_rate']:.1%})"
        )
        unans_cell = (
            f"{s['unanswerable_abstained']}/{s['unanswerable_count']} "
            f"({s['unanswerable_abstain_rate']:.1%})"
        )
        adv_cell = (
            f"{s['adversarial_abstained']}/{s['adversarial_count']} "
            f"({s['adversarial_abstain_rate']:.1%})"
            if s.get("adversarial_count")
            else "—"
        )
        lines.append(
            f"| `{arm}` "
            f"| {ans_cell} "
            f"| {unans_cell} "
            f"| {adv_cell} "
            f"| {s['abstain_f1']:.3f} "
            f"| {s['balanced_accuracy']:.3f} "
            f"| {s['triggered_count']}/{s['total_queries']} / {s.get('short_circuited_count', 0)} "
            f"| {s['total_pruned_blocks']} / {s['total_dag_protected_blocks']} "
            f"| {s['p50_ms']} / {s['p95_ms']} "
            f"| {s['total_input_tokens']} (${s['estimated_cost_usd']:.5f}) |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "3-arm (off / uncertain / always) TrueSpan Gemini Decisions 1 abstention benchmark"
        )
    )
    parser.add_argument("--url", default="http://127.0.0.1:8883", help="TrueSpan service base URL")
    parser.add_argument(
        "--token-env", default="MRMEM_AML_TOKEN", help="Env var holding Bearer token"
    )
    parser.add_argument("--user-id", default="demo:companion", help="Target user_id")
    parser.add_argument("--preset", default="v4.1_interactive", help="TrueSpan readout preset")
    parser.add_argument(
        "--dataset", type=Path, default=None, help="JSON/JSONL benchmark dataset path"
    )
    parser.add_argument(
        "--builtin-companion-suite",
        action="store_true",
        help="Run built-in 12-question companion smoke & abstention calibration suite",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=list(DEFAULT_ARMS),
        choices=list(DEFAULT_ARMS),
        help="Decision modes to compare",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout seconds")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    if args.dataset is not None:
        dataset = load_dataset(args.dataset)
    elif args.builtin_companion_suite:
        dataset = list(BUILTIN_COMPANION_SUITE)
    else:
        parser.error("Specify either --dataset <path> or --builtin-companion-suite")

    if any(arm != "off" for arm in args.arms):
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from _paid_api_guard import PaidApiBudgetGuard

        PaidApiBudgetGuard(label="eval_abstain_decisions_bypass:gemini-decision-1")

    token = (os.environ.get(args.token_env) or "").strip()
    search_fn = make_http_searcher(
        base_url=args.url,
        token=token,
        user_id=args.user_id,
        preset=args.preset,
        timeout=args.timeout,
    )
    try:
        report = evaluate_arms(dataset, search_fn, arms=args.arms)
    except urllib.error.URLError as exc:
        print(f"ERROR: failed to reach {args.url}: {exc}", file=sys.stderr)
        return 2

    print(format_markdown_table(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
