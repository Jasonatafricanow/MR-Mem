"""Readout-time bypass on a decision model (Bailian System One, ``decision-model-preview``).

Memory stays honest recall (conflicts are not a compile product): this is a per-question
judgement made at Search, written as one note in front of the readout that says only what the
messages found say, and decides nothing. Two rules, fixed before answering and measured on the
holdout BEAM 100k 60 questions, two passes (2026-10-31):

- contradiction: a question the model calls "yesno" (has the person done / had it), where one of
  the person's messages among the raw hits says it did (affirm >= 0.5) and another says it never
  did (deny >= 0.5), gets a note quoting both. 4 of 6 contradiction questions 0 -> 0.75-0.875,
  none other touched: 50.3 -> 55.4.
- absence: a question it calls "specific" (some detail of the person's own), where it judges the
  detail asked for is not stated by the person in the hits (only in the assistant's suggestions,
  or nowhere), gets a note saying so. 14 questions noted (4 abstention): +2.1.

Any failure (the endpoint down, rate limits past the retries) leaves the readout as it is.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from mr_mem_aml._http import _ssl_context as _ssl_context
from mr_mem_aml._http import _urlopen
from mr_mem_aml.redaction import infer_trust_zone, scrub_egress_text

log = logging.getLogger(__name__)

KINDS = {
    "yesno": "问人自己有没有做过、有没有过某件事（回答是或否）",
    "specific": "问人自己的某个具体信息：是什么、有哪些、为什么、怎么做的",
    "other": "让助手给建议或写东西、总结、列举顺序、计算时间间隔、问最新状态等",
}
SAID = {
    "affirm": {
        "type": "noul",
        "instructions": "在这条消息里，说话的人（Person/User，不是 Assistant）是否明确说过："
        "问题所问的那件事已经做过、发生过或成立？"
        "人只是在提问、打算或请求帮助，不算；助手说的不算。",
    },
    "deny": {
        "type": "noul",
        "instructions": "在这条消息里，说话的人（Person/User，不是 Assistant）是否明确说过："
        "问题所问的那件事从没做过、没有发生或不成立？",
    },
}
WHERE = {
    "person": "问题要的那个具体信息，人（User）自己在消息里说过",
    "assistant_only": "这个具体信息只在助手（Assistant）的建议、方案或示例里出现过，"
    "人没有说过自己用了、做了或定了",
    "absent": "这些消息里根本没有问题要的那个具体信息（话题可能聊过，但没有这个信息）",
}
USEFUL = {
    "useful": {
        "type": "noul",
        "instructions": "候选消息附带：消息时间；所属 SB（这条消息所在的那件事，编译时写下的"
        "理解）。回答这个问题时，这条消息里有没有用得上的信息：问题所问的那件事本身（包括它某个时候的状态、"
        "后来的更新或更正、发生的时间和先后），或者关于这个人自己的情况、经历、偏好、计划（哪怕夹在"
        "请人帮忙写东西、改东西的消息里）？只是同一话题的泛泛内容，不算。",
    }
}
CONTRA = {
    "en": (
        "[Note from the memory search: on what the question asks, the person's own messages"
        " disagree]\n- One message of the person's says it did happen: {a}\n- Another says it"
        " never did: {d}"
    ),
    "zh": "【记忆检索的说明：关于问题所问的事，人自己的说法不一致】\n- 一条消息说做过：{a}\n"
    "- 另一条说从没做过：{d}",
}
ABSENT = {
    "en": (
        "[Note from the memory search: in the messages found, the person never states what the"
        " question asks for; {why}]"
    ),
    "zh": "【记忆检索的说明：找到的消息里，人自己从没说过问题要的这个信息；{why}】",
}
WHY = {
    "en": {
        "assistant_only": "it appears only in the assistant's suggestions or examples, not as"
        " something the person said they did, used or decided",
        "absent": "it does not appear in them",
    },
    "zh": {
        "assistant_only": "它只出现在助手的建议或示例里，人没有说过自己用了、做了或定了",
        "absent": "这些消息里没有它",
    },
}


@dataclass(frozen=True)
class Message:
    role: str  # "user" | "assistant"
    content: str
    record_id: str = ""
    occurred_at: str | None = None
    speaker: str = ""


_SLOTS = threading.Semaphore(16)  # System One takes about 20 calls a second per workspace


class DecisionBypass:
    """``config``: {"base_url" or "base_url_env": an OpenAI-compatible base that serves System One
    (the Token Plan base, or a Bailian workspace's; not the public dashscope base), "api_key_env",
    "model", "timeout", "workers", "hits"}; the endpoint is that base + "/systemone"."""

    def __init__(self, config: dict, *, privacy: dict | None = None) -> None:
        base = config.get("base_url") or os.environ.get(config.get("base_url_env", ""), "")
        if not base:
            raise ValueError("decision: no base_url (or its base_url_env is unset)")
        self.url = base.rstrip("/") + "/systemone"
        self.trust_zone = infer_trust_zone(base, config.get("trust_zone"))
        self._redact_credentials = (
            bool(privacy.get("cloud_redact_credentials", True)) if privacy is not None else False
        )
        self._redact_pii = (
            bool(privacy.get("cloud_redact_pii", False)) if privacy is not None else False
        )
        self.key_env = config.get("api_key_env", "DASHSCOPE_API_KEY")
        self.model = config.get("model", "decision-model-preview")
        self.timeout = float(config.get("timeout", 30))
        self.workers = int(config.get("workers", 16))
        self.total_timeout = float(config.get("total_timeout", 15))
        if self.timeout <= 0 or self.total_timeout <= 0 or self.workers < 1:
            raise ValueError("decision timeouts and workers must be positive")
        self._local = threading.local()
        self._lock = threading.Lock()
        self._stats = {
            "requests": 0,
            "notes": 0,
            "failures": 0,
            "timeouts": 0,
            "last_outcome": "not_checked",
        }
        self.hits = int(config.get("hits", 30))  # the raw hits judged, in search order
        # the "never stated" note says, in effect, that the answer is not there: the nearest to
        # an answer Search may not give (AML: Search must not generate final answers), and on
        # PersonaMem it was put on 42 of 62 questions; off unless asked for
        self.absence = bool(config.get("absence", False))
        # the note in front of the readout (``note``); off when the model only judges the hits
        self.notes = bool(config.get("note", True))

    def _scrub_state(self, obj):
        if isinstance(obj, str):
            return scrub_egress_text(
                obj,
                trust_zone=self.trust_zone,
                redact_credentials=self._redact_credentials,
                redact_pii=self._redact_pii,
            )
        if isinstance(obj, dict):
            return {k: self._scrub_state(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._scrub_state(v) for v in obj]
        return obj

    def _ask(self, state: dict, questions: dict) -> dict:
        if self.trust_zone == "cloud" and (self._redact_credentials or self._redact_pii):
            state = self._scrub_state(state)
        body = json.dumps({"model": self.model, "state": state, "questions": questions}).encode()
        key = os.environ.get(self.key_env, "")
        for attempt in range(5):
            request = urllib.request.Request(
                self.url,
                data=body,
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            remaining = self._remaining()
            if not _SLOTS.acquire(timeout=remaining):
                raise TimeoutError("decision concurrency wait exceeded deadline")
            delay = min(8, 2**attempt)
            try:
                with _urlopen(
                    request, timeout=min(self.timeout, self._remaining())
                ) as response:
                    return json.loads(response.read())["answers"]
            except urllib.error.HTTPError as exc:
                if exc.code != 429 and exc.code < 500:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = max(delay, float(retry_after)) if retry_after else delay
                except ValueError:
                    pass
            except TimeoutError:
                raise
            except OSError:
                pass
            finally:
                _SLOTS.release()
            remaining = self._remaining()
            if delay >= remaining:
                raise TimeoutError("decision retry exceeds deadline")
            time.sleep(delay)
        raise RuntimeError("decision model: gave up after retries")

    def _remaining(self) -> float:
        remaining = getattr(self._local, "deadline", 0) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("decision deadline exceeded")
        return remaining

    def health(self) -> dict:
        with self._lock:
            stats = dict(self._stats)
        stats["status"] = (
            "not_checked"
            if stats["last_outcome"] == "not_checked"
            else "degraded"
            if stats["last_outcome"] in ("failure", "timeout")
            else "available"
        )
        return {"configured": True, "total_timeout": self.total_timeout, **stats}

    def note(self, question: str, hits: list[Message], lang: str = "en") -> str | None:
        # The caller stops waiting even if an underlying socket is slow to return.
        deadline = time.monotonic() + self.total_timeout

        def run():
            self._local.deadline = deadline
            return self._note(question, hits, lang)

        with self._lock:
            self._stats["requests"] += 1
        pool = ThreadPoolExecutor(1)
        future = pool.submit(run)
        note, outcome = None, "ok"
        try:
            note = future.result(timeout=max(0, deadline - time.monotonic()))
        except TimeoutError:
            outcome = "timeout"
        except Exception as exc:  # noqa: BLE001 - external decision API fail-soft; no PII/URL logged
            outcome = "failure"
            log.warning("decision bypass skipped (%s)", type(exc).__name__)
        finally:
            future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            self._stats["last_outcome"] = outcome
            self._stats["notes"] += int(note is not None)
            self._stats["failures"] += int(outcome == "failure")
            self._stats["timeouts"] += int(outcome == "timeout")
        return note

    def rank(self, question: str, cards: list[str], total: float = 120.0) -> list[float]:
        """How sure the model is that each raw hit holds something for the question (System One
        ``noul``, 0..1), each judged with its message time and the SB it belongs to. For dropping
        the hits it is least sure of (``line_read.judge``), not for ordering the rest: ordering by
        its scores lost to the search (2026-11-08, LCE_OPEN_ITEMS 5.28, 5.38)."""
        deadline = time.monotonic() + total

        def judge(card: str) -> float:
            self._local.deadline = deadline
            return float(
                self._ask({"question": question, "candidate": card}, USEFUL)["useful"]["noul"]
            )

        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(judge, cards))

    def _note(self, question: str, hits: list[Message], lang: str = "en") -> str | None:
        """The note for this question over its raw hits (search order), or None."""
        lang = lang if lang in CONTRA else "en"
        hits = hits[: self.hits]
        if not hits:
            return None
        kind = self._ask(
            {"question": question},
            {
                "kind": {
                    "type": "choice",
                    "instructions": "这个问题属于哪一类？",
                    "criteria": KINDS,
                }
            },
        )["kind"]["choice"]
        if kind == "yesno":
            return self._contradiction(question, hits, lang)
        if kind == "specific" and self.absence:
            return self._absence(question, hits, lang)
        return None

    @staticmethod
    def _shown(m: Message) -> str:
        # as measured (2026-10-31): the role/speaker and the words, no ids or times added
        who = m.speaker or ("User" if m.role == "user" else "Assistant")
        return f"{who}: {m.content}"

    def _contradiction(self, question: str, hits: list[Message], lang: str) -> str | None:
        # the person's messages only: the model sometimes takes the assistant's words for theirs.
        # A long message is judged by its first 6000 characters, as measured; leaving it out lost
        # one of the four contradictions noted.
        mine = [m for m in hits if m.role == "user"]
        if len(mine) < 2:
            return None
        deadline = self._local.deadline

        def judge(m):
            self._local.deadline = deadline
            self._remaining()
            return self._ask({"question": question, "message": self._shown(m)[:6000]}, SAID)

        with ThreadPoolExecutor(self.workers) as pool:
            scores = list(
                pool.map(
                    judge,
                    mine,
                )
            )
        a = max(range(len(mine)), key=lambda i: scores[i]["affirm"]["noul"])
        d = max(range(len(mine)), key=lambda i: scores[i]["deny"]["noul"])
        if a == d or scores[a]["affirm"]["noul"] < 0.5 or scores[d]["deny"]["noul"] < 0.5:
            return None

        def quote(i: int) -> str:
            return json.dumps(self._shown(mine[i])[:3000], ensure_ascii=False)

        return CONTRA[lang].format(a=quote(a), d=quote(d))

    def _absence(self, question: str, hits: list[Message], lang: str) -> str | None:
        # each hit by its head, as measured: the topic of a message is in its first lines, and
        # requiring whole messages under 15000 characters judged no BEAM question at all (60.1 ->
        # 55.5 on the holdout, 2026-10-31)
        messages = "\n\n".join(self._shown(m)[:500] for m in hits)[:15000]
        where = self._ask(
            {"question": question, "messages": messages},
            {
                "src": {
                    "type": "choice",
                    "instructions": "问题要的具体信息在这些对话消息里是什么情况？",
                    "criteria": WHERE,
                }
            },
        )["src"]["choice"]
        return None if where not in WHY[lang] else ABSENT[lang].format(why=WHY[lang][where])
