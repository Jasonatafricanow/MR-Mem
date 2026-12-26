"""Work scene, two-step compile (user 2026-10-23/24; design 4.1, 4.2, 4.6).

The work scene is centred on the person: the person decides, the agent carries out. An SB is
"what happened -> what the person did":

  step 1 (one call per window) writes the SBs: one per point the person makes (a message with
         several independent points gives several), each with the agent messages it responds to,
         the situation in plain words (the agent's own wording, self-assessment and pet phrases
         washed out) and the person's move. An SB is a projection, not a notebook (user
         2026-10-22/24): the
         situation in one or two sentences, the move as what the person settled; the details stay
         in the raw text. A report nobody answered is no SB of its own: when the person answers
         it, it goes into that point's situation. No earlier steps are shown: writing and linking
         are separate.
  step 2 (one call per window) places them: each SB gets candidates retrieved with its own text
         (runtime), and the model says which of them it builds on - the decision being carried
         out, or the person's own earlier decision or judgement brought back, changed or reversed,
         however far back. Sharing a concept is not building on.

The chat scene is centred on the dialogue (the interaction is the content) and does not use this
module. The prompt follows the person's language, decided once per user ("zh" or "en"); the rules
are
the same in both, only the wording, the examples and the output language differ.
Strings never quote with ASCII double quotes inside the JSON (models break the JSON with them)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from mr_mem.contracts.compile_profile import (
    PROFILE_POLICIES,
    CompileProfile,
    parse_compile_profile,
    scrub_forbidden_numbers_lossless,
)

ARROW = {"zh": " → 人：", "en": " -> Person: "}
NO_MOVE = {"zh": "（无回应）", "en": "(no response)"}
_CJK = re.compile(r"[一-鿿]")
_WORD = re.compile(r"[A-Za-z]+")


_NOTICE = re.compile(r"^\s*<task-notification>")


def is_noise(role: str, text: str) -> bool:
    """Background notices and the "No response requested." that follows them."""
    text = (text or "").strip()
    return role == "system" or text == "No response requested." or bool(_NOTICE.match(text))


def person_language(texts: list[str]) -> str:
    """ "zh" or "en" from the person's own messages only (the agent's process talk is often in
    another language: a mixed session follows the person). Chinese characters are counted
    against English words: code names in a Chinese sentence do not make it English."""
    cjk = sum(len(_CJK.findall(t)) for t in texts)
    words = sum(len(_WORD.findall(t)) for t in texts)
    return "zh" if cjk and cjk >= words else "en"


def content_of(situation: str, move: str, lang: str) -> str:
    """A move the person raises on their own has no situation: the content starts at the arrow."""
    if not move:
        return situation
    return f"{situation}{ARROW[lang]}{move}" if situation else f"{ARROW[lang].lstrip()}{move}"


def split_content(content: str) -> tuple[str, str]:
    """(situation, move) of an SB written by this module; move is "" for content without the
    arrow."""
    for arrow in ARROW.values():
        if content.startswith(arrow.lstrip()):
            return "", content[len(arrow.lstrip()) :]
        if arrow in content:
            situation, move = content.split(arrow, 1)
            return situation, move
    return content, ""


# --- step 1 ---------------------------------------------------------------------

STEP1 = {
    "zh": (
        "你是长期记忆系统的语义编译器。下面是人和编程 Agent 的工作对话。工作场景以人为主：人是"
        "决策主体，内容是项目的真实进度和问题。把 NEW 编成语义块（SB）：每个 SB 是“发生的情况 "
        "→ 人的动作”。先把 NEW 连同 CONTEXT 整体读懂，再写。\n"
        "\n"
        "输出\n"
        "moves：人的每一点各一项。人一条消息里有几处各自独立的意思（有没有编号都一样），就是几"
        "项。\n"
        "  - msg：人这条消息的 M 编号。\n"
        "  - about：这一点针对的 Agent 消息（M 编号，通常是人开口前那一两条汇报里和这一点有关"
        "的部分）；人主动提出的新需求可以为空。\n"
        "  - situation：只写 about 里 Agent 那边带来的、人这一点所回应的那部分：出了什么问题、"
        "得到了什么结果、提了什么方案或问题。一句话，最多 60 字。Agent 列了好几点、人只回应其"
        "中一两点，就只写那一两点；人只是同意或让它继续，就只写它提议做什么。点出关键的具体对"
        "象（哪个功能、哪个文件、起决定作用的那个数字），单独读得懂，不写“这个问题”“该方案”这"
        "种指代。不写 Agent 的执行过程、逐项清单和汇报里的枝节，不沿用它的措辞和自我评价；细节"
        "留在原文里，SB 是理解不是转述。人说的话不写进 situation；about 为空（人主动提出）时 s"
        "ituation 留空。\n"
        "  - move：只写人在这一点上定下了什么：决定了什么、纠正成什么、否定了什么、要求做什么"
        "、问了什么。一两句，最多 80 字，写出他定下的具体内容（比如选定的键、格式、取舍、标准"
        "），保留他的关键词，不整段抄原话，不重复 situation 已写的内容。人同意或让 Agent 照做"
        "时，写出他采纳的具体内容（比如「同意导出改用 CSV、按日期分文件」），不只写「同意」「"
        "让它继续」。\n"
        "  - happened：说的时候这件事是否已经发生。人的决定、纠正、反馈本身是已发生（true）；"
        "人提出的以后要做的计划是 false。\n"
        "  - matter：剥去「人／Agent」转述外壳的纯净具体事理命题"
        "（一句话写出哪个模块或问题＋定下的具体做法或结论）。\n"
        "  - logic：可选，无则填 null。仅当这一点体现了可跨项目复用的架构权衡、排障方法论、"
        "契约／机制设计准则时，剥离具体文件名、库名、接口名，用一句话写出底层结构关系；"
        "常规改格式、催进度、纯事实确认必须填 null。\n"
        "几个会话交错在一个窗口里时，消息前标着会话（会话A、会话B……）：不同会话是不同的事，人"
        "的一点只回应同一会话里的 Agent 消息，about 只列同一会话的，situation 也只写那个会话里"
        "的事。\n"
        "没人回应的 Agent 汇报不单独成 SB：人后来回应它，就写进那一点的 situation，about 列上"
        "它；人始终没回应，不编。\n"
        "situation 和 move 都用第三人称写：人写作「人」，Agent 写作「Agent」（原文里 Agent 对"
        "人说的「你」指人，「我」指 Agent），不用「你」「我」。\n"
        "内容里说到的相对时间，按消息时间换成 YYYY-MM-DD 或 YYYY-MM-DD HH:MM。\n"
        "\n"
        "明确承接的步骤可填 after，引用 STEPS 的 N 编号或本次 JSON 中更早的 b 编号。\n"
        "{settlement_rule} 同一条人类消息含多个独立事项时，每个 move 的 from 和 to "
        "逐字引用属于该事项的起止文字。\n"
        "用中文写。只输出紧凑 JSON，字符串里不要用英文双引号（引用用「」）：\n"
        '{{"moves":[{{"msg":"M5","about":["M3","M4"],"situation":"...","move'
        '":"...","happened":true,"matter":"...","logic":null}}]}}\n'
        "\n"
        "STEPS（更早的步骤）：\n{steps}\n\n"
        "CONTEXT（之前的消息，只供理解，不编译）：\n"
        "{context}\n"
        "\n"
        "NEW：\n"
        "{new}"
    ),
    "en": (
        "You are the semantic compiler of a long-term memory system. Below is a work conversat"
        "ion between a person and a coding agent. A work conversation is centred on the person"
        ": the person decides, and the content is the real progress of the project and its pro"
        'blems. Compile NEW into semantic blocks (SBs): each SB is "what happened -> what the'
        ' person did". Read NEW together with CONTEXT as a whole first, then write.\n'
        "\n"
        "Output\n"
        "moves: one item per point the person makes. A message with several independent points"
        " (numbered or not) gives several items.\n"
        "  - msg: the M id of the person's message.\n"
        "  - about: the agent messages this point responds to (M ids; usually the part of the "
        "report just before the person spoke that this point is about); empty for a new reques"
        "t the person raises on their own.\n"
        "  - situation: only the part of what the agent brought in about that this point of th"
        "e person responds to: what went wrong, what came out, what it proposed or asked. One "
        "sentence, at most 40 words. When the agent lists several points and the person answer"
        "s one or two, write only those; when the person just agrees or lets it go on, write o"
        "nly what it proposed to do. Name the key specific object (which feature, which file, "
        'the number that decides it) so the SB reads on its own, never "this issue" or "the'
        " proposal\". Leave out the agent's process, item-by-item lists and the side details o"
        "f its report, and do not carry over its wording or self-assessment; the details stay "
        "in the raw text: an SB is understanding, not a retelling. What the person said does n"
        "ot go into the situation; when about is empty (the person raises it on their own) the"
        " situation is empty.\n"
        "  - move: only what the person settled on it: what they decided, corrected it to, ref"
        "used, asked to be done, or asked. One or two sentences, at most 50 words, giving the "
        "specific content they settled (the key, format, trade-off or standard they chose), ke"
        "eping their key words; do not copy the whole message or repeat what the situation alr"
        "eady says. When the person agrees or lets the agent go ahead, write the specific cont"
        'ent they adopted (e.g. "agrees to switch the export to CSV, one file per day"), not'
        ' just "agrees" or "lets it go on".\n'
        "  - happened: whether it had already happened when said. The person's decision, corre"
        "ction or feedback itself has (true); a plan the person sets for later has not (false)"
        ".\n"
        "  - matter: de-wrapped concrete semantic proposition stripping 'the person / the agent' "
        "wrappers, stating the specific component/problem and settled action/conclusion in one "
        "sentence.\n"
        "  - logic: optional (null when absent). ONLY when the point expresses a reusable "
        "architectural trade-off, debugging methodology, or mechanism/contract principle, write "
        "one domain-agnostic sentence stripping concrete filenames, library names, and endpoints; "
        "set to null for routine edits, status checks, or plain scheduling.\n"
        "When several sessions interleave in one window, each message is marked with its sessi"
        "on (session A, session B ...): different sessions are different work; a point of the "
        "person responds only to agent messages of the same session, about lists only those, a"
        "nd the situation is about that session only.\n"
        "A report of the agent that nobody answered is no SB of its own: when the person answe"
        "rs it later, it goes into that point's situation, with it in about; if the person nev"
        "er answers it, it is not compiled.\n"
        'Write situation and move in the third person: "the person" and "the agent" (in th'
        'e messages, the agent\'s "you" is the person and its "I" is the agent); never "yo'
        'u" or "I".\n'
        "Write a relative time in the content as YYYY-MM-DD or YYYY-MM-DD HH:MM, resolved agai"
        "nst the message time.\n"
        "\n"
        "For an explicit continuation, after may name an N id from STEPS or an earlier "
        "b id in this JSON.\n{settlement_rule} If a person's message contains separate matters, "
        "quote the exact start and end of each move's own passage in from and to.\n"
        "Write in English. Return only compact JSON, no double quotes inside strings:\n"
        '{{"moves":[{{"msg":"M5","about":["M3","M4"],"situation":"...","move'
        '":"...","happened":true,"matter":"...","logic":null}}]}}\n'
        "\n"
        "STEPS (earlier steps):\n{steps}\n\n"
        "CONTEXT (earlier messages, for understanding only, not compiled):\n"
        "{context}\n"
        "\n"
        "NEW:\n"
        "{new}"
    ),
}

WHO = {"zh": {"user": "人", "assistant": "Agent"}, "en": {"user": "Person", "assistant": "Agent"}}
SETTLEMENT_RULE = {
    "zh": (
        '仅当本人原话明确报告同一事项已完成、取消或改期，填 settles，如 ["N1"]。'
        '只引用标记为进行中的 N 或本次输出前面尚未发生的 b。问句、猜测、助手汇报均省略。\n'
        '可选关系数组（仅限本人原话陈述，问句、假设、玩笑及纯助手消息一律省略）：\n'
        '- updates（如 ["N2"]）：单向合理状态演进——本人陈述表明某一可变状态、居住地、配置、'
        '习惯或偏好随时间发生了真实变化'
        '（如「之前没做过→现在做过了」「以前用 A→现在换成了 B」），引用更早的 N 或前序 b；\n'
        '- contradicts（如 ["N2"]）：不可逆历史事实矛盾——本人陈述与 STEPS 中更早的本人确认事实'
        '在不可逆既有经历或同一历史锚点上直接互斥'
        '（如「之前明确说跑过马拉松→现在说从没跑过马拉松」；'
        '绝不用于正常状态演进或改主意），引用更早的 N 或前序 b；\n'
        '- forgets（如 ["N1"]）：本人明确要求忘掉或撤回某历史事项时，引用该历史 N 或前序 b。'
    ),
    "en": (
        'Set settles (e.g. ["N1"]) only when the person explicitly reports completion, '
        'cancellation or rescheduling of that same matter. Target an in-progress N or an '
        'earlier pending b in this output. Omit for questions, speculation and agent reports.\n'
        'Optional relation arrays (person\'s own statement only; omit for questions, '
        'hypotheticals, jokes and assistant messages):\n'
        '- updates (e.g. ["N2"]): monotonic state evolution over time — mutable state, '
        'residence, setup, habit or preference changed (e.g. "had not done X -> now did X", '
        '"used A -> switched to B"), targeting an earlier N or b;\n'
        '- contradicts (e.g. ["N2"]): irreversible historical fact contradiction — directly '
        'mutually exclusive with an earlier confirmed fact of the person on an irreversible past '
        'experience or the same historical anchor (e.g. "ran a marathon in 2021 -> never ran a '
        'marathon"; never use for normal state evolution or changing plans), targeting an earlier '
        'N or b;\n'
        '- forgets (e.g. ["N1"]): when the person explicitly asks to forget or retract an earlier '
        'matter, targeting that earlier N or b.'
    ),
}
SESSION = {"zh": "会话", "en": "session "}


def is_human_peer(role: str, speaker: str = "") -> bool:
    """Another human participant in a multi-person chat (not the primary user, not an AI agent)."""
    from mr_mem_aml.source_store import named_speaker

    spk = named_speaker(speaker)
    return role not in ("user", "assistant", "system") or (role == "assistant" and bool(spk))


def paragraphs(text: str) -> list[str]:
    """A message's paragraphs as step 1 numbers them and the readout cuts them: the blocks between
    blank lines, a fenced code block whole and on its own. A message of one is one paragraph."""
    out, cur, fence = [], [], False
    for line in text.replace("\r", "").split("\n"):
        opens = line.lstrip().startswith("```") and not fence
        if opens and cur:  # code starts a paragraph of its own
            out.append("\n".join(cur))
            cur = []
        if line.lstrip().startswith("```"):
            fence = not fence
        if not line.strip() and not fence:
            if cur:
                out.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
        if (
            line.lstrip().startswith("```") and not fence and not opens
        ):  # code closed: its paragraph ends
            out.append("\n".join(cur))
            cur = []
    if cur:
        out.append("\n".join(cur))
    if len(out) >= 2:
        return out
    stripped = text.strip()
    if len(out) == 1 and "```" not in text and len(stripped) >= 240:
        line_spans = [
            (m.start(), m.end())
            for m in re.finditer(r"[^\r\n]+", text)
            if m.group(0).strip()
        ]
        if len(line_spans) >= 2:
            spans: list[tuple[int, int]] = []
            blk_s, blk_e = line_spans[0]
            for ls, le in line_spans[1:]:
                if blk_e - blk_s >= 280:
                    spans.append((blk_s, blk_e))
                    blk_s, blk_e = ls, le
                else:
                    blk_e = le
            spans.append((blk_s, blk_e))
            if len(spans) >= 2 and spans[-1][1] - spans[-1][0] < 100:
                prev_s, _ = spans[-2]
                _, last_e = spans.pop()
                spans[-1] = (prev_s, last_e)
            if len(spans) >= 2:
                return [text[s:e] for s, e in spans]
    return [stripped]


def is_code(paragraph: str) -> bool:
    return paragraph.lstrip().startswith("```")


def code_lines(paragraph: str) -> list[str]:
    """The lines inside a code paragraph's fences, as step 1 numbers them (from 1)."""
    body = paragraph.split("\n")[1:]
    return body[:-1] if body and body[-1].strip().startswith("```") else body


def piece_spans(text: str) -> list[tuple[int, int]]:
    """Where each paragraph of paragraphs(text) sits in text: (start, end) character offsets."""
    out, pos = [], 0
    for p in paragraphs(text):
        i = text.find(p, pos)
        i = pos if i < 0 else i
        out.append((i, i + len(p)))
        pos = i + len(p)
    return out


def item_spans(text: str, items) -> list[list[int]]:
    """Paragraph numbers k and (k, first line, last line) of a code paragraph, as character
    spans."""
    spans, out = piece_spans(text), []
    for item in sorted(items, key=span_key):
        k = item if isinstance(item, int) else item[0]
        if not 1 <= k <= len(spans):
            continue
        s, e = spans[k - 1]
        if isinstance(item, int):
            out.append([s, e])
            continue
        para = text[s:e]
        lines = code_lines(para) if is_code(para) else para.split("\n")
        pos, at = (para.find("\n") + 1 if is_code(para) else 0), []
        for line in lines:
            at.append(pos)
            pos += len(line) + 1
        lo, hi = max(item[1], 1), min(item[2], len(lines))
        if lo <= hi:
            out.append([s + at[lo - 1], s + at[hi - 1] + len(lines[hi - 1])])
    return out


PLAIN = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'}


def _fold(text: str) -> tuple[str, list[int]]:
    """Lowercased, whitespace runs as one space, quotes made plain; with each kept character's
    place."""
    out, where, space = [], [], False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not space and out:
                out.append(" ")
                where.append(i)
            space = True
            continue
        out.append(PLAIN.get(ch, ch).lower())
        where.append(i)
        space = False
    return "".join(out), where


def anchor(text: str, first: str, last: str) -> list[int] | None:
    """The span from the words ``first`` to the words ``last`` as step 1 copied them, or None;
    the shortest such span when the words come more than once."""
    a, b = _fold(str(first or "").strip())[0], _fold(str(last or "").strip())[0]
    if not a:
        return None
    t, where = _fold(text)
    best, i = None, t.find(a)
    if i < 0:
        return None
    while i >= 0:
        j = t.find(b, i) if b else -1
        end = j + len(b) if j >= 0 else i + len(a)
        if j >= 0 or not b:
            if best is None or end - i < best[1] - best[0]:
                best = (i, end)
        i = t.find(a, i + 1)
    if best is None:  # the last words not found after any: the first words alone
        i = t.find(a)
        best = (i, i + len(a))
    return [where[best[0]], where[best[1] - 1] + 1]


def _numbered(lang: str, label: str, message: dict, tag: str = "") -> str:
    """A NEW message; a long one in numbered paragraphs (M3.1, M3.2 ...) that turns may point to."""
    paras = paragraphs(message["text"])
    if len(paras) < 2:
        return _line(lang, label, message, None, tag)
    body = []
    for k, p in enumerate(paras, 1):
        if is_code(p):  # numbered lines, so a part can point to the lines it is about
            body.append(
                f"({label}.{k}) {p.split(chr(10))[0]}\n"
                + "\n".join(f"  {j}| {line}" for j, line in enumerate(code_lines(p), 1))
                + "\n  ```"
            )
        else:
            body.append(f"({label}.{k}) {p}")
    return _line(lang, label, {**message, "text": ""}, 0, tag).rstrip() + "\n" + "\n".join(body)


def _line(lang: str, label: str, message: dict, limit: int | None, tag: str = "") -> str:
    if message["role"] == "user":
        who = WHO[lang]["user"]
    elif message.get("speaker"):
        who = str(message["speaker"])
    else:
        who = WHO[lang].get(message["role"], message["role"])
    when = f" {message['time']}" if message.get("time") else ""
    return f"[{label}{when}{tag} {who}] {message['text'][:limit]}"


_WORK_CONTINUATION_ACK_RE = re.compile(
    r"^(?:继续|接着(?:写|改|跑|做|弄)?|往下(?:写|推进)?|好[，, ]*继续|行[，, ]*继续|"
    r"可以[，, ]*继续|按这个(?:来|改|推进)|"
    r"go ahead|continue|proceed|keep going|looks good,? continue|lgtm,? continue|"
    r"run (?:it|tests)|next)[,!.，。！？\s]*$",
    re.IGNORECASE,
)
_COMPANION_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|thanks|thank you|ok|okay|got it|sure|bye|good morning|"
    r"好的|收到|谢谢|好|明白|没问题)[,!.，。！？\s]*$",
    re.IGNORECASE,
)

_COMMON_FORBIDDEN_NUM_PATS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[$€£¥]\s*\d"), "currency amount"),
    (re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)"), "clock/stopwatch time"),
    (re.compile(r"(?<!\d)\d+(?:\.\d+)?\s*%"), "percentage"),
    (re.compile(r"(?<![A-Za-z0-9_-])(?:19|20)\d{2}(?!\d)"), "4-digit year/date"),
    (re.compile(r"(?<![A-Za-z0-9_-])\d{5,}(?![A-Za-z0-9_-])"), "5+ digit number"),
    (
        re.compile(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?!\d)",
            re.IGNORECASE,
        ),
        "calendar date",
    ),
    (re.compile(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日号]"), "Chinese calendar date"),
)

_TECH_EXTRA_FORBIDDEN_NUM_PATS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\d)\d+\.\d+(?!\d)"), "decimal metric"),
    (
        re.compile(
            r"(?<![0-9a-zA-Z_])(?=[0-9a-f]{7,40}(?![0-9a-zA-Z_]))(?:[0-9]+[a-f]|[a-f]+[0-9])[0-9a-f]*"
        ),
        "git commit SHA",
    ),
    (
        re.compile(r"(?:\b(?:L\d{2,5}|lines?\s+\d{1,5})\b|第\s*\d{1,5}\s*行)", re.IGNORECASE),
        "line number",
    ),
    (
        re.compile(
            r"(?<!\d)\d+(?:\.\d+)?\s*(?:ms|msec|sec|seconds|MB|GB|KB|"
            r"chars|tokens|毫秒|秒|字符)(?![a-zA-Z])",
            re.IGNORECASE,
        ),
        "measurement unit",
    ),
)

WORK_PROFILE_NOTE = {
    "zh": (
        "\n## 工作编译偏好（compile_profile=work：编程 Build 与文字类工作统一双轴契约）\n"
        "- 轴 A（客观推进断面）：完成了什么 → 遇到什么真阻碍／证伪及如何解决 → 当前停在哪。\n"
        "- 轴 B（人侧决策思考）：人的取舍决策、架构／结构设计与原创思考。\n"
        "- 允许 0 人侧切片产出块（例如人只敲「继续」时，信息量在助手实际落地产出中），"
        "免除 >=88% 人侧覆盖率限制。\n"
        "- 过程噪音治理：连敲「继续」、改措辞拉扯、中间工具试错与全绿例行巡检坍缩为 "
        "NOOP / SKIP，不生成冗余 SB；"
        "未绑定的细枝末节由 raw_base 原文子切片混合检索兜底。\n"
        "- 边类型正交隔离：严格区分同节点状态修订覆盖 updates（如参数连改三次折叠为"
        "单节点修订）与有向推进轨迹步 after。\n"
        "- SB 文本保留模块名／文件名／核心概念，禁写具体小数指标、提交 SHA、行号、"
        "耗时／字节单位、金额、百分比与具体日期。\n"
    ),
    "en": (
        "\n## Work Compile Profile (compile_profile=work: unified Coding + Writing 2-axis"
        " contract)\n"
        "- Axis A (objective progression): what was completed -> genuine"
        " blocker/falsification & resolution -> current stopping point.\n"
        "- Axis B (human decisions): explicit trade-offs, architectural/editorial design"
        " choices, and original theses.\n"
        "- Zero-user outcome SBs are allowed (when the user only says 'continue', capture"
        " the assistant's decisive outcome); >=88% user coverage is waived.\n"
        "- Collapse 'continue' acks, wording churn, intermediate tool retries, and routine"
        " all-green checks to NOOP/SKIP; raw_base hybrid search covers details.\n"
        "- Strictly separate same-node revisions (updates) from directed trajectory steps"
        " (after).\n"
        "- Keep module/file/concept identifiers in SB text; forbid raw decimals, commit"
        " SHAs, line numbers, latency/size units, currency, percentages, and dates.\n"
    ),
}

COMPANION_PROFILE_NOTE = {
    "zh": (
        "\n## 个人陪伴编译偏好（compile_profile=companion）\n"
        "- 重点保留具体个人事项、生活偏好、关系事件、定性状态变化与独立复现类别（Surface-3）。\n"
        "- 严格遵守人侧有效发言覆盖率 >=88%，禁止无用户锚点的纯助手块。\n"
        "- 例行只读绿灯巡检标 NOOP，通用客套辅导标 SKIP；updates 单向追新，"
        "forgets 墓碑归档零泄漏。\n"
        "- SB 文本禁写金额、时刻、百分比、4 位年份与具体日历日期（具体数值留在原文由 "
        "raw_base 检索兜底）。\n"
    ),
    "en": (
        "\n## Companion Compile Profile (compile_profile=companion)\n"
        "- Retain concrete personal matters, lifestyle preferences, relationship events,"
        " qualitative state changes, and independent recurrence categories.\n"
        "- Enforce >=88% substantive user-turn coverage and forbid orphan 0-user"
        " pure-assistant SBs.\n"
        "- Mark routine read-only all-green checks NOOP and generic boilerplate SKIP; use"
        " monotonic updates and zero-leakage forgets.\n"
        "- Forbid currency, clock times, percentages, 4-digit years, and calendar dates in"
        " SB text (raw_base retains exact numbers).\n"
    ),
}


class NumericOnlyViolation(ValueError):
    """Raised when SB validation fails solely because SB text embeds forbidden numeric/date
    literals."""


def is_work_continuation_ack(text: str) -> bool:
    return bool(_WORK_CONTINUATION_ACK_RE.match((text or "").strip()))


def find_forbidden_number_violations(texts: Sequence[str], *, technical: bool = True) -> list[str]:
    pats = list(_COMMON_FORBIDDEN_NUM_PATS)
    if technical:
        pats.extend(_TECH_EXTRA_FORBIDDEN_NUM_PATS)
    violations: list[str] = []
    for idx, raw in enumerate(texts, 1):
        t = (raw or "").strip()
        if not t:
            continue
        for pat, label in pats:
            m = pat.search(t)
            if m:
                violations.append(f"SB#{idx} text contains forbidden {label} '{m.group(0)}'")
    return violations


def scrub_step1_data_numbers_lossless(data: object, *, technical: bool = True) -> bool:
    """In-place final-retry scrubber on parsed step-1 JSON preserving all topology edges."""
    changed = False
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                cleaned = scrub_forbidden_numbers_lossless(item["text"], technical=technical)
                if cleaned != item["text"]:
                    item["text"] = cleaned
                    changed = True
    elif isinstance(data, dict) and isinstance(data.get("moves"), list):
        for item in data["moves"]:
            if not isinstance(item, dict):
                continue
            for field in ("situation", "move"):
                if isinstance(item.get(field), str) and item[field].strip():
                    cleaned = scrub_forbidden_numbers_lossless(item[field], technical=technical)
                    if cleaned != item[field]:
                        item[field] = cleaned
                        changed = True
    return changed


def _resolve_profile_enum(compile_profile: str | CompileProfile | None) -> CompileProfile:
    if compile_profile is None:
        return CompileProfile.LEGACY
    return parse_compile_profile(compile_profile)


def step1_prompt(
    lang: str,
    new: list[dict],
    context: list[dict],
    steps: Sequence[str] = (),
    *,
    compile_profile: str | CompileProfile | None = None,
) -> str:
    """new / context: {"role", "text", "time"?, "session"?}; NEW messages are M1, M2 ... in order.
    Sessions are marked A, B ... (order of first appearance) only when more than one is present."""
    order = list(dict.fromkeys(m.get("session") for m in [*context, *new]))
    tag = (
        (lambda m: f" {SESSION[lang]}{chr(65 + order.index(m.get('session')) % 26)}")
        if len(order) > 1
        else (lambda m: "")
    )
    prof = _resolve_profile_enum(compile_profile)
    template = STEP1[lang]
    if prof == CompileProfile.WORK:
        template = template.replace("\nSTEPS", WORK_PROFILE_NOTE[lang] + "\nSTEPS", 1)
    elif prof == CompileProfile.COMPANION:
        template = template.replace("\nSTEPS", COMPANION_PROFILE_NOTE[lang] + "\nSTEPS", 1)
    return template.format(
        steps="\n".join(steps) or "-",
        settlement_rule=SETTLEMENT_RULE[lang],
        context="\n".join(_line(lang, "", m, 600, tag(m)).replace("[ ", "[", 1) for m in context)
        or "-",
        new="\n".join(_line(lang, f"M{i + 1}", m, None, tag(m)) for i, m in enumerate(new)),
    )


HOLD_KINDS = ("self", "peer", "other", "assistant")
STANCE_KINDS = ("fact", "claim", "critique", "plan", "question", "affect", "hypothetical")
_EMPTY_LOGIC = {"", "null", "none", "nil", "-", "n/a", "无", "暂无"}
_REF_FIELDS = ("after", "settles", "updates", "contradicts", "forgets")
_NON_ASSERTIVE_Q_RE = re.compile(
    r"\b(?:asks|asked|asking|wonders|wondering|inquires|inquired|queries)\b"
    r"|询问|提问|追问|打听|问(?:起|及|到|了|是否|有没有|怎么|为什么|能不能)",
    re.I,
)
_ASSERTIVE_OVERRIDE_RE = re.compile(
    r"\b(?:decided|decides|completed|finished|done|canceled|cancelled|rescheduled|postponed"
    r"|switched|changed|moved|now\s+uses?|forget|forgets|retract|retracted|never\s+(?:ran|been|did))\b"
    r"|决定|完成|做完|取消|改期|延到|推迟|改为|换成|搬到|搬去|现在用|已经|跑完|忘掉|忘记|撤回|从没|从未",
    re.I,
)
_HYPOTHETICAL_RE = re.compile(
    r"\b(?:hypothetical|hypothetically|joking|jokes|joked|sarcastic|sarcasm"
    r"|suppose|supposing|pretend|what\s+if)\b"
    r"|假设|假如|倘若|如果说|调侃|开玩笑|反讽|戏称|打个比方",
    re.I,
)
_POLITE_FORGET_RE = re.compile(
    r"\b(?:can|could|would|please)\b.*\b(?:forget|erase|delete|remove|retract)\b"
    r"|\b(?:forget|erase|delete|retract)\b"
    r"|(?:请|麻烦|能不能|可不可以|帮我).*(?:忘掉|忘记|删掉|删除|撤回)|(?:忘掉|忘记|撤回)",
    re.I,
)


def allows_settlement(holder: str, stance: str) -> bool:
    return holder in ("", "self") and stance in ("", "fact", "claim", "plan", "critique")


def _allows_relation_mutation(
    raw_holder: str,
    raw_stance: str,
    sb_text: str,
    user_texts: Sequence[str] = (),
    *,
    allow_polite_forget: bool = False,
) -> bool:
    """Gate compiles emitting `settles`/`updates`/`contradicts`/`forgets`:
    - When explicit holder/stance are provided (legacy fixtures), enforce `allows_settlement`.
    - When stance is omitted (new prompt), block pure unresolved questions and hypotheticals/jokes
      via lightweight surface predicate checks."""
    if not allows_settlement(raw_holder, raw_stance):
        return False
    if raw_stance:
        return True
    person_clause = sb_text.split("; the assistant")[0].split("，助手")[0].strip()
    if _HYPOTHETICAL_RE.search(person_clause):
        return False
    cleaned_user = [u.strip() for u in user_texts if u and u.strip()]
    if cleaned_user and all(_HYPOTHETICAL_RE.search(u) for u in cleaned_user):
        return False
    is_polite_forget = allow_polite_forget and (
        bool(_POLITE_FORGET_RE.search(person_clause))
        or any(_POLITE_FORGET_RE.search(u) for u in cleaned_user)
    )
    if _NON_ASSERTIVE_Q_RE.search(person_clause) and not _ASSERTIVE_OVERRIDE_RE.search(
        person_clause
    ):
        if not is_polite_forget:
            return False
    if person_clause.endswith(("?", "？")) and not _ASSERTIVE_OVERRIDE_RE.search(person_clause):
        if not is_polite_forget:
            return False
    if (
        cleaned_user
        and all(u.endswith(("?", "？")) for u in cleaned_user)
        and not _ASSERTIVE_OVERRIDE_RE.search(person_clause)
    ):
        if not is_polite_forget:
            return False
    return True


def _clean_optional_field(val: object) -> str:
    if val is None or isinstance(val, bool):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _EMPTY_LOGIC else s


def parse_step1(
    data: dict, roles: list[str], sessions: list | None = None, *,
    n_steps: int = 0, invalid: list | None = None, texts: list[str] | None = None,
    compile_profile: str | CompileProfile | None = None,
) -> list[dict]:
    """SBs in the order their last message was said: {"sources": [message indexes], "situation",
    "move", "happened", ...}. Unknown ids are dropped; a move whose msg is not the person's is
    dropped unless work profile allows zero-user outcome SBs; about keeps only earlier agent
    messages of the person's own session."""
    if not isinstance(data, dict) or not isinstance(data.get("moves"), list):
        raise ValueError("'moves' must be a list")
    prof = _resolve_profile_enum(compile_profile)
    policy = PROFILE_POLICIES[prof]
    ids = {f"M{i + 1}": i for i in range(len(roles))}
    out = []
    kept = {}
    for at, m in enumerate(data["moves"]):
        if not isinstance(m, dict):
            continue
        msg_id = str(m.get("msg", "")).strip()
        i = ids.get(msg_id)
        sit_txt = str(m.get("situation", "")).strip()
        move_txt = str(m.get("move", "")).strip()
        if i is None:
            if not policy.allow_zero_user_outcome_sb:
                continue
            about_only = sorted(
                {
                    ids[a.strip()]
                    for a in m.get("about") or []
                    if isinstance(a, str) and a.strip() in ids and roles[ids[a.strip()]] != "user"
                }
            )
            if not about_only or not (sit_txt or move_txt):
                continue
            sources = about_only
            is_user_anchor = False
        else:
            if roles[i] != "user":
                if not policy.allow_zero_user_outcome_sb or not (sit_txt or move_txt):
                    continue
                about = {
                    ids[a.strip()]
                    for a in m.get("about") or []
                    if isinstance(a, str)
                    and a.strip() in ids
                    and roles[ids[a.strip()]] != "user"
                    and ids[a.strip()] <= i
                    and (sessions is None or sessions[ids[a.strip()]] == sessions[i])
                }
                sources = sorted(about | {i})
                is_user_anchor = False
            else:
                if not move_txt:
                    continue
                about = {
                    ids[a.strip()]
                    for a in m.get("about") or []
                    if isinstance(a, str)
                    and a.strip() in ids
                    and roles[ids[a.strip()]] != "user"
                    and ids[a.strip()] < i
                    and (sessions is None or sessions[ids[a.strip()]] == sessions[i])
                }
                sources = sorted(about | {i})
                is_user_anchor = True
        matter = _clean_optional_field(m.get("matter"))
        logic = _clean_optional_field(m.get("logic"))
        raw_holder = str(m.get("holder") or "").strip().lower()
        raw_stance = str(m.get("stance") or "").strip().lower()
        stance = raw_stance if raw_stance in STANCE_KINDS else ""
        holder = (
            raw_holder if raw_holder in HOLD_KINDS else ("self" if is_user_anchor else "assistant")
        )
        u_raw = (
            [texts[i]]
            if (is_user_anchor and i is not None and texts and 0 <= i < len(texts))
            else ()
        )
        can_mut = _allows_relation_mutation(raw_holder, raw_stance, move_txt or sit_txt, u_raw)
        can_fgt = _allows_relation_mutation(
            raw_holder, raw_stance, move_txt or sit_txt, u_raw, allow_polite_forget=True
        )
        out.append(
            {
                "sources": sources,
                "situation": sit_txt,
                "move": move_txt,
                "happened": m.get("happened") is not False,
                "matter": matter,
                "logic": logic,
                "holder": holder,
                "stance": stance,
                "after": m.get("after"),
                "settles": m.get("settles") if can_mut else (),
                "updates": m.get("updates") if can_mut else (),
                "contradicts": m.get("contradicts") if can_mut else (),
                "forgets": m.get("forgets") if can_fgt else (),
            }
        )
        if is_user_anchor and i is not None and texts and (m.get("from") or m.get("to")):
            own, missed = _fragments(texts, {i}, {}, m.get("from"), m.get("to"))
            if not missed:
                about_set = {s for s in sources if s != i}
                out[-1]["pointers"] = {"own": {**dict.fromkeys(about_set), **own},
                                       "parts": [], "chars": True}
        kept[at] = out[-1]
    _order_step_refs(out, kept, n_steps, invalid)
    return out


def check_step1(
    data: dict,
    roles: list[str],
    sessions: list | None = None,
    *,
    compile_profile: str | CompileProfile | None = None,
    texts: list[str] | None = None,
) -> None:
    """A step-1 answer that leaves most of the person's messages without an SB is a broken answer
    (seen with deepseek-v4-flash: now and then one item and done), not a reading: ask again."""
    prof = _resolve_profile_enum(compile_profile)
    policy = PROFILE_POLICIES[prof]
    sbs = parse_step1(data, roles, sessions, texts=texts, compile_profile=prof)
    people = [i for i, r in enumerate(roles) if r == "user"]
    if prof == CompileProfile.LEGACY:
        covered = {b["sources"][-1] for b in sbs if b["move"]}
        if len(people) >= 2 and len(covered) * 2 < len(people):
            raise ValueError(f"SBs for {len(covered)} of the person's {len(people)} messages")
        return
    if policy.min_user_span_coverage > 0.0 and people:
        substantive = [
            i for i in people
            if not texts or not _COMPANION_GREETING_RE.match((texts[i] or "").strip())
        ]
        covered = {i for b in sbs for i in b["sources"] if roles[i] == "user"}
        covered_sub = len(covered & set(substantive))
        if substantive and (covered_sub / len(substantive)) < policy.min_user_span_coverage:
            min_pct = int(policy.min_user_span_coverage * 100)
            raise ValueError(
                f"companion profile requires >= {min_pct}% user coverage "
                f"(covered {covered_sub}/{len(substantive)})"
            )
    if policy.enable_final_retry_numeric_scrub:
        sb_texts = [f"{b['situation']} {b['move']}".strip() for b in sbs]
        num_errs = find_forbidden_number_violations(
            sb_texts, technical=(prof == CompileProfile.WORK)
        )
        if num_errs:
            raise NumericOnlyViolation("; ".join(num_errs))


def tail_start(
    roles: list[str], scene: str = "work", speakers: Sequence[str] | None = None
) -> int | None:
    """Where the unfinished end of a window starts (it goes to the next window). Work: an unanswered
    agent run, which the person's answer will close; chat: the person's last words before the
    assistant answers (with no assistant in the window, as between people, nothing waits)."""
    spks = list(speakers) if speakers is not None else [""] * len(roles)
    has_ai = any(r == "assistant" and not s for r, s in zip(roles, spks, strict=False))
    if scene == "chat":
        if not roles or roles[-1] != "user" or not has_ai:
            return None
        start = len(roles) - 1
        while start > 0 and roles[start - 1] == "user":
            start -= 1
        return start
    last_user = max((i for i, r in enumerate(roles) if r == "user"), default=None)
    if last_user is None or last_user == len(roles) - 1:
        return None
    return last_user + 1


# --- step 1, slim4 (trial, 2026-10-26) ---------------------------------------------
# The SB written as in the bbz_diag slim4 prompt: one SB per stretch whose "what was done, how it
# came out" has one answer, its turns spanning the agent's messages too, the summary being what was
# done, the result and the person's decision or reservation. Only the interface differs from slim4:
# M ids, a CONTEXT, no links (step 2 places). Chinese and English (the person's language); the work
# and the chat scene alike.



# The chat scene's step 1 by the thing talked about (user 2026-10-31): an SB is the thing being
# talked about, over as many messages as the talk stays on it ("I had breakfast - what did you
# have - a sandwich - he prefers noodles" is one SB); what exactly was said stays in the raw text,
# which the raw search finds, so the SB holds what the raw search cannot give: what is being
# talked about and what came of it. The Line's stretches carry how one thing led to the next.
# Who talks and what each message is (own words, pasted material, others' talk) the model reads
# from the words. The JSON is the chat step 1's, read by parse_step1_chat.
STEP1_TOPIC = {
    "zh": (
        "你是 SemanticBlock（SB）编译器。把下面这段对话编译成 SB。\n"
        "\n"
        "先看清这段对话：是谁在说（人和助手，还是几个人之间；原文里有名字就用名字），每条消息是"
        "什么——某人自己的话，贴进来的材料（文档、规则、代码、日志、数据、别人的聊天记录），还是"
        "没有内容的寒暄。\n"
        "\n"
        "## SB 是什么\n"
        "1. SB 是最小的完整语义理解单元（既不断章取义，也不把一整场事件的发展过程捏成段摘要）："
        "多条消息只有在共同补完同一个具体主张、同一个问题的一问一答、针对同一判断紧接着的一句直接赞同／保留／反驳"
        "（如一方判断「某模型还有后训练空间」、对方紧接着答「试过训练所以对后训练空间谨慎」），"
        "或同一个微事件（拆开会残缺或曲解原意）时，才归为这一个 SB。"
        "即使还在同一桩大事件里，只要对话往下推进到了下一个独立的论点、展开新的具体经历／案例、新的因果／机制解释、"
        "明显的情绪态度转折、新的现实阻碍或行动抉择（例如围绕同一场争议，依次讲「起因与对同事偏信外人的不满」"
        "→「主张合同相对性与非排他」→「质疑垄断信息双向收费但愿为真实服务付费」→「面对施压权衡成本后让步」），"
        "每一步推进都必须另起新的 SB（用 after 连回上一步），"
        "把事件整体的起承转合留给下一层的「段」来概括。"
        "一条消息里对几件事分别做了决定、纠正、评价或提出独立主张（哪怕没有写成 1、2、3），"
        "每件事各成一个 SB，或者归进它所回应的那一点的 SB，不要合成一个；"
        "同一条消息可以出现在几个 SB 的 turns 里。例：「报表先不改，"
        "下周再说。数据库就用 PostgreSQL 了。你接着把登录页做完」是三件事：报表暂缓、选定数据库、"
        "继续做登录页。助手一连几条汇报讲的是几件不同的事，也是几个 SB。"
        "但围绕同一个具体判断紧邻的一句直接附和／保留／反驳、"
        "过渡语、补充说明或直接追问不要拆碎成单句碎片。没有内容的寒暄不成 SB。\n"
        "2. SB 写的是理解，不是记录。用清晰的主干写：主语（谁）+ 谓语（做了什么：询问、讲述、"
        "解释、建议、决定、纠正、拒绝、给出……）+ 宾语（哪件事）。宾语写到能认出是哪一件事为止："
        "「吃了拉面」「改用 PostgreSQL」「去京都」，不写成「吃了东西」「改了方案」「出行」，让"
        "问到这件事的问题能找到它。当人阐述想法或跨多轮推进同一件事时，写出人的核心结论与推理链"
        "（因为 A 所以 B，但 C 所以倾向 D），不要只写成「人分析了……」这种空泛概括。一道题、一个"
        "报错、一段代码、一份文档，用它是哪一类来说（「怎么把菜谱换算到大一号的烤盘」「装打印机驱动"
        "时报错」），不抄它的文字：拉面什么口味、数值、价位、算式、代码、报错原文、参数和配置的名"
        "字、清单、步骤、原文里写着的日期，一律留在原文里，靠索引取，编一遍没有用。\n"
        "3. 人在一件事里说的每一点（决定、纠正、要求、提问、理由、判断、对自己情况的讲述）都要写"
        "到，每一点写它的主干和逻辑（定了什么、否定了什么、为什么、要什么、问什么），里面的具体细节留在原文；"
        "人说的话和助手随后对它的回答、所做的事在同一个 SB 里：先写人的每一点，再写助手。助手只"
        "写它给了哪一类东西（一个解释、一段代码、一份计划、一个算出的结"
        "果），不写给的内容。人对助手或对事情的评价（批评、不满、肯定）照原意写，不改成中性的说"
        "法。人在问的写成询问，玩笑、段子、反讽或假设按原语气标明（如「调侃」「假设」），绝不写成"
        "既定事实。原文没说的不加：不拿它和以前的话比较，不下「矛盾」"
        "「重复」这类判断，不写后来才发生的事。\n"
        "4. 人给出的、从此以后都要遵守的指令或长期偏好（以后都……、每次……、我更喜欢……），单独"
        "成一个 SB，standing 填 true；这一个 SB 要写出指令本身说的是什么。一次性的决定（这次用哪"
        "个、先不做什么）不是长期指令，standing 填 false。\n"
        "5. 贴进来、转发或交给助手改写的文字（文档、规则、代码、日志、数据、别人的话、别的 AI 或 "
        "Agent 的报告、待润色的稿子）不是人自己的阐述，人不一定认可：在它所为的那件事的 SB 里写"
        "明是转贴，并用一句话概括它讲的是什么（只写主旨，不抄细节），如「人转贴 Agent 的交接报告，"
        "报告讲……」；原文标"
        "着「[用户转贴]」的就是转贴。不为它的内容另立 SB，人对它的回应和决定照常写。但稿子里写"
        "的是人自己的事（本人的经历、身体状况、计划），那是人的讲述，照第 2 条写，"
        "不论它出现在人的消息里，还是出现在助手复述的原稿里。人的消息里哪几"
        "段是贴进来的，写在这个 SB 的 pasted 里（写法同 turns）；没有就不写。\n"
        "\n"
        "## 每个 SB 的字段\n"
        "6. text：按第 2、3 条写，能说清就尽量短，通常一到两句话。"
        '主语：人和助手的对话写"人""助手"，'
        "不用人设或系统提示里的名字；几个人之间写他们的名字（没有名字写说话者 A／B）。"
        "时间只解析一层：这件事"
        "本身说是在相对的时间发生或要发生（昨天、上周、下个月、三年之前），而那条消息带着消息时"
        '间，就在这几个字旁边写上它对应的日期或月份："昨天（2022-08-21）赢了比赛""约 2023 年'
        '（三年之前）我说过十年前去过冰岛"；内容里再套着的时间（十年前）原样留着，不往下推算。'
        "\n"
        "7. when 和 status 说这件事到这个 SB 结束时的状态：已经发生或成立填 before、confirmed；"
        "没发生 before、negated；安排好了的 after、likely（有日期写上，如 after 2024-03-31）；只"
        "是提议或推荐、没被接受的 after、unknown；取消或不做的 after、negated。助手说了不等于那件"
        "事发生了；助手汇报它已经做完的事、查到的结果，是 before、confirmed，汇报里附带的建议不改"
        "变这个状态（在 text 里写「建议……」）。when 说的是那件事，"
        "不是「决定」这个动作：约定、改期定下的是一件还没发生的事，按那件事写 after、likely 和"
        "它的日期，也不为「尚未发生」另立一个 SB。做出的一次性决定本身填 before、confirmed。\n"
        '8. turns 写这件事所在的消息范围（"M3-M20"，只有一条写 "M3"）。只有一条消息确实被拆成'
        "多个独立议题、这件事从消息中途开始或结束时，才写 from（照原文抄下它开头的几个词）或 to"
        "（结尾的几个词），且各段范围互不重叠；单议题消息一律不写 from/to。\n"
        "9. after 写这一步是在哪些更早的步骤的基础上推进的：执行那一步定下的事、汇报那件事的结"
        "果、回头改那一步的决定、在同一桩事里把那一步的想法接着往下推进一步、"
        "或中间隔了别的轮次之后回到同一件事（紧接着补完同一个具体点的追问标「同」合并在同一 SB 里；"
        "推进到新论点或新转折标「新」并用 after 接上一步）。可以接几步、一步，"
        "或者一步都不接；不接是正常的，不要硬连。方向改了、换了做法仍是同一件事，接回去。"
        "话头相接、时间重合、字面相近、同一类事又发生一次、"
        "同属一个大项目或同一门课（项目级收拢归 Tree，after 只接同一件具体事的推进或重提），"
        "都不是接的理由。只写它直接接的那一步，更早的前因由那一步自己往回接。"
        "编号只能用 STEPS 里的 N 编号，"
        "或本次 JSON 里排在它前面的 SB 的序号（第一个是 b1）；没有可接的就不写 after。\n"
        "{settlement_rule}\n"
        "10. 向量定位字段（让每个 SB 在高维空间站准位置）：\n"
        "  - matter（必填字符串）：剥去「人说／人认为／某某回应／助手给出」等对话转述外壳、"
        "不带状态标记的纯净具体事理命题（一句话写出具体是什么事＋核心判断或结果，保留具体对象锚点，"
        "如「看车后绕开车商直接联系车主被朋友指责不守规矩，对朋友偏信车商说法感到不满」"
        "「项目数据库选定使用 PostgreSQL」）。\n"
        "  - logic（可选字符串，无则填 null 或省略）：仅当该 SB 含有明确的因果机制、"
        "利益／契约／权力结构、博弈权衡、评判准则、方法论，或可迁移的人际／心理互动结构"
        "（即使包裹在情绪倾诉或吐槽中，例如「团队在分歧中偏信外部角色说法而否定当事人解释」"
        "「面对对方施压时权衡坚持的收益与代价而选择让步」）时，剥离具体领域和场景名词"
        "（不出现具体看车、车主、门卫、某股票、某软件库、人名等专名），"
        "用一句话写出它背后可跨领域复用的底层关系模式"
        "（如「反对凭借信息渠道垄断进行无实质增值的双向抽成，认可按真实履约价值付费」"
        "「双边契约的违约责任仅约束缔约双方，公开挂牌信息不自动对第三方形成排他绑定」）。"
        "若只是日常起居、饮食购物、行程约定、纯事实记录、操作流水或简单问答，"
        "必须填 null（或省略），严禁强行拔高编造大道理。\n"
        "\n"
        "## 在哪里停\n"
        "一次回答最多大约 {cap} 个 SB。按顺序编；下一件事会让你超出这个数时，就停在它前面；后面"
        "的消息在下一次回答里编。\n"
        "\n"
        "## 输出\n"
        "先写 ANALYSIS：第一行写是谁在说、有哪几类消息；然后为人的每一条消息按顺序写一行，"
        "说明它在哪一点上，以及是否跨出了当前事件段（自然断点）：\n"
        "- 「M1：新：这一点主张或事件的简短名称」——当前事件脉络内开启的新认知点"
        "（如事件的起因、推进出的新论点、新原因、态度反应或行动转折；未离开当前这桩事，不标断）；\n"
        "- 「M5：新（断）：新事件的简短名称」——自然断点：话题离开前一桩事件，"
        "转到另一件不相干的事、插入独立题外话、或开启新会话／隔了很久；\n"
        "- 「M5：同 M3」——中间没插进别的事，只是在补完 M3 那同一个具体意思本身"
        "（话分多条发完、对同一点的简短追问确认或细节补充，拆开会残缺）；\n"
        "- 「M5：回 M3」——中间隔了别的点或别的事之后，又回到 M3 那一点接着说；\n"
        "- 「M5：拆：报表先不改——新（断）：报表暂缓；数据库就用 PostgreSQL——回 M2；"
        "登录页——同 M3」——一条消息里讲了几点独立意思时，每部分写开头的几个词并标明类别"
        "（多点消息里顺嘴带过的一句插话不标「（断）」，不切断前后脉络）。\n"
        "注意：只有多条消息在共同补完同一个具体点时才标「同 M3」；"
        "只要在同一桩事里推进到了新的独立论点、新机制解释、情绪反应或行动转折，"
        "一律标「新」（不带「（断）」，在 JSON 里用 after 连回上一步），"
        "留给后面的「段」去汇总整桩事件的转折过程；只有真正换到另一桩事件时才标「新（断）」。"
        "只要中间隔了别的点再回来，一律写「回 M3」，绝不跨着别的点合并。"
        "助手的消息跟着它回答的那条人的消息。不加方括号。\n"
        "然后另起一行写 JSON:，后面只跟合法 JSON 数组（字符串里不用英文双引号，引用用「」）。"
        "ANALYSIS 里的每一个认知点正好对应一个 SB：\n"
        "- 一行「新」或「新（断）」连同紧随其后补完它的各行「同」合并为一个 SB，"
        "turns 覆盖它们全部，text 写出这一个最小语义单元清晰完整的意思；"
        '标了「新（断）」的 SB 加上 "break":true；\n'
        "- 每一行「回 M3」（含拆行里标「回 M3」的子项）都单独另起一个新 SB"
        "（保证每个 SB 的消息范围连续，绝不并回旧 SB），after 指回 M3 所在的 SB；\n"
        '- 拆开的消息各部分分别归入它那一点的 SB，未分段消息被拆开时用独立的 "from" 和 "to" '
        "字段指明起止词：\n"
        '[{{"turns":"M1-M3","text":"人质疑看车收费与车商垄断车源信息双向收费，但表示愿为实际服务付费，'
        '小林回应看法。","matter":"反对看车收费及二手车商垄断信息双向收费，认可为实际履约服务付费",'
        '"logic":"反对凭借信息渠道垄断进行无实质增值的双向抽成，认可按真实履约价值付费",'
        '"when":"before","status":"confirmed",'
        '"standing":false,"after":["N2"]}},\n'
        ' {{"turns":"M7,M8.1-M8.4","from":"报表先不改","to":"下周再看",'
        '"text":"人决定报表先不改、下周再看，助手确认。","matter":"决定暂缓修改报表至下周",'
        '"logic":null,"when":"before",'
        '"status":"confirmed","standing":false,"break":true}},\n'
        ' {{"turns":"M9-M10","text":"人回到数据库索引进度询问，助手汇报已建好。",'
        '"matter":"询问数据库索引进度并获知已建好","logic":null,'
        '"when":"before","status":"confirmed","standing":false,'
        '"after":["b1"]}}]\n'
        "（没有 after 的不写 after；没有底层机制的 logic 填 null 或省略；"
        '不是自然断点的不写 break；人的消息里有贴进来的文字时加上 "pasted":"M3.2-M3.4"。）\n'
        "JSON 之后另起一行写 STOP: M<k>，k 是你编到的最后一条消息。\n"
        "\n"
        "STEPS（更早的步骤，供连线，不编译；可能来自别的会话或别的 agent）：\n"
        "{steps}\n"
        "\n"
        "CONTEXT（之前的消息，只供理解，不编译）：\n"
        "{context}\n"
        "\n"
        "NEW：\n"
        "{new}"
    ),
    "en": (
        "You are a SemanticBlock (SB) compiler. Compile the conversation below into SBs.\n"
        "\n"
        "First see what the conversation is: who is talking (a person and an assistant, or "
        "several people; use their names when the words give them), and what each message is: "
        "someone's own words, material pasted in (a document, rules, code, a log, data, a "
        "transcript of other people's talk), or small talk with nothing in it.\n"
        "\n"
        "## What an SB is\n"
        "1. An SB is the smallest complete unit of semantic understanding (neither distorted out "
        "of context nor collapsed into a whole-episode stretch summary): several messages form one "
        "SB only when they together complete one specific point, a direct Q&A exchange, an "
        "immediate one-line agreement/reservation/rebuttal on that exact same point, or one "
        "micro-event (where splitting would leave one-line fragments incomplete). Even within the "
        "same ongoing episode, whenever the talk advances to a new distinct argument, unfolds a "
        "new supporting case/experience, gives a new causal/structural reason, shifts "
        "emotional/attitudinal stance, hits a new obstacle, or makes an action turn, start a new "
        "SB (linking back via after), leaving the episode's overall progression and turns to the "
        "stretch layer. When one message decides, corrects, judges or raises several independent "
        "points (numbered or not), each is an SB of its own, or goes into the SB of the point it "
        "answers; do not merge them into one. One message can appear in the turns of several SBs. "
        "E.g. 'Leave the report as it is until next week. We'll use PostgreSQL. Go on and finish "
        "the login page' is three things: the report put off, the database chosen, the login page "
        "continued. The assistant's reports in a row on different things are several SBs too. Do "
        "not slice short continuations, clarifications, or immediate one-line counter-reactions "
        "on the exact same single claim into standalone fragments. Small talk with nothing in it "
        "is no SB.\n"
        "2. An SB holds understanding, not a record. Write its clear trunk: "
        "subject (who) + verb (what they did: asks, tells, explains, suggests, decides, corrects, "
        "refuses, gives ...) + object (which matter). The object goes as far as telling which "
        "matter it is: 'had ramen', 'moved to PostgreSQL', 'a trip to Kyoto', never 'ate "
        "something', 'changed the plan', 'a trip', so that a question about it finds it. When "
        "the person reasons through a matter or develops it across turns, include their core "
        "conclusion and reasoning chain (because A -> B, yet C -> leans D) instead of hollow "
        "labels like 'analyzed the topic'. A problem, an error, a piece of code or a document is "
        "named by what kind it is ('how to scale a recipe to a larger pan', 'an error while "
        "installing a printer driver'), not by its text: which kind of ramen, values, prices, "
        "formulas, code, the text of an error, names of parameters and settings, lists, steps, "
        "and dates written in the words all stay in the raw text, which the index reaches; "
        "writing them again adds nothing.\n"
        "3. Every point the person makes on a matter (a decision, correction, request, question, "
        "reason, judgement, something about themselves) is written, each by its core and logic "
        "(what was decided, refused, why, asked for, asked), specific details staying in the raw "
        "text. What the person says and what the assistant then answers or does on it are the "
        "same SB: the person's points first, then the assistant. Of the assistant write only "
        "what kind of thing it gave (an explanation, a piece of code, a plan, a worked result), "
        "not what was in it. The person's judgement of the assistant or of things (criticism, "
        "displeasure, approval) is written as meant, not turned neutral. What the person asks is "
        "written as a question, and jokes, sarcasm, or hypotheses are marked in their original "
        "tone (never as confirmed facts). Add nothing the raw text does not say: do not compare "
        "it with what was said before, do not call it a contradiction or a repetition, and write "
        "nothing that happened later.\n"
        "4. An instruction or lasting preference the person gives that is meant to hold from now "
        "on (\"always ...\", \"whenever ..., do ...\", \"I prefer ...\") is an SB of its own, "
        "standing true; this one SB says what the instruction itself is. A one-off decision "
        "(which to use this time, what to put off) is no lasting instruction: standing false.\n"
        "5. Text pasted in, forwarded, or handed to the assistant to rewrite (documents, rules, "
        "code, logs, data, someone else's words, another AI's or agent's report, a draft to "
        "polish) is not the person's own account, and the person may not agree with it: the SB "
        "of the matter it is for says it was pasted and sums up in one sentence what it is about "
        "(the gist, no details), e.g. 'The person pastes the agent's handoff report, which "
        "covers ...' (text marked "
        "[用户转贴] or [pasted] is pasted). Its contents get no SBs of their own; the person's "
        "response or decision on it is written as usual. But where the text is about the person "
        "themselves (their own experience, health, plans), that is the person's account: write "
        "it by rule 2, whether it is in the person's message or in the original the assistant "
        "repeats back. Which paragraphs of the person's message are pasted goes into this SB's "
        "pasted (written like turns); none: leave it out.\n"
        "\n"
        "## The fields of an SB\n"
        "6. text: by rules 2 and 3, as short as tells it, usually one or two sentences. Subject: "
        'in a chat with an assistant write "The person" and "the assistant", never a name from a '
        "persona or a system "
        "prompt; between people use their names (speaker A / B when the words give none). Time, "
        "one level only: when the thing itself is said to have happened or to be coming at a "
        "relative time (yesterday, last week, next month, three years ago) and its message "
        "carries a message time, write the date or month it works out to beside the words: \"won "
        "a tournament yesterday (2022-08-21)\", \"about 2023 (three years ago) I said I had been "
        "to Iceland ten years before\"; a time inside the thing (ten years before) stays as said, "
        "not worked out further.\n"
        "7. when and status: where the thing stands when this SB ends: it happened or holds, "
        "before and confirmed; it did not, before and negated; it is arranged, after and likely "
        "(add its date, \"after 2024-03-31\"); only proposed or recommended and not taken up, "
        "after and unknown; called off, after and negated. The assistant saying it does not make "
        "it happen; the assistant reporting what it has done or found is before and confirmed, "
        "and a suggestion that comes with the report does not change that (the text says "
        "'suggests ...'). "
        "when is about the thing, not about the act of deciding: an appointment or a new date "
        "sets something still to come, so it is after and likely with its date, and there is no "
        "SB of its own for 'has not happened yet'. A one-off decision that has been made is "
        "before and confirmed.\n"
        '8. turns: the run of messages the thing is in ("M3-M20", or "M3" for one). Only when '
        "one message is genuinely split across distinct independent matters and this SB starts "
        "or ends midway through it, from copies the first few words and to the last few (with "
        "non-overlapping spans); never write from/to on a single-matter message.\n"
        "9. after: which earlier steps this one builds on - carrying out what that step settled, "
        "reporting how that matter came out, going back to change that step's decision, advancing "
        "to the next argument or turn on the same episode, or coming back to the same matter "
        "after other turns came between (immediate turns completing the exact same point stay in "
        "one SB via same; new arguments/turns start a new SB and link via after). It can build on "
        "several steps, "
        "on one, or on none; building on none is normal, do not force a link. A changed "
        "direction or another way is still the same matter: link back. Words following "
        "words, times overlapping, similar wording, the same kind of thing happening again, "
        "being part of one big project or course alone (project-level grouping belongs to Tree, "
        "while after is for continuing or revisiting the same specific matter): "
        "none of these is building on. Write only the step it "
        "builds on directly; earlier causes are reached through that step's own links. "
        "Use only the N ids in STEPS, or the number of an SB earlier in this "
        "JSON (the first is b1); nothing to build on: no after.\n"
        "{settlement_rule}\n"
        "10. Vector positioning fields:\n"
        "  - matter (required string): de-wrapped concrete semantic proposition stripping dialogue "
        "wrappers like 'The person says / the assistant gives' and status tags, stating the "
        "specific matter and core claim/outcome cleanly.\n"
        "  - logic (optional string, null when absent): ONLY when the SB expresses an explicit "
        "causal mechanism, incentive/contract/power structure, strategic trade-off, evaluative "
        "principle, methodology, or transferable interpersonal/psychological relational dynamic "
        "(even when voiced inside an emotional/grievance turn, e.g. 'close ties deferring to "
        "external strangers' lecturing over an insider's firsthand explanation'), write one "
        "domain-agnostic sentence stripping concrete domain nouns (no specific real-estate, "
        "ticker, library, role-title, or person names) to capture the reusable underlying "
        "relational pattern. For routine daily events, meals/shopping/schedules, factual logs, or "
        "simple Q&A, set logic to null (never invent forced abstractions).\n"
        "\n"
        "## Where to stop\n"
        "One answer holds about {cap} SBs at most. Compile in order; when the next thing would "
        "take you past that, stop before it; the messages after it are compiled in the next "
        "answer.\n"
        "\n"
        "## Output\n"
        "First write ANALYSIS: one line on who is talking and what kinds of messages there are; "
        "then one line for each message of the person's, in order, saying which matter it is on "
        "and whether the talk hit a natural topic breakpoint:\n"
        "- 'M1: new: <short name of the matter>' — a matter not being talked about just before "
        "it, along the current course of talk (no topic break);\n"
        "- 'M5: new (break): <short name of the matter>' — natural breakpoint: the talk leaves "
        "the previous course completely for an unrelated matter, an off-topic aside, a new "
        "session, or after a long pause;\n"
        "- 'M5: same M3' — with no other matter in between, still on the matter named on the line "
        "of M3 where that matter began (a follow-up, asking further about or adjusting what the "
        "assistant just gave on it, more details, a reaction, a correction);\n"
        "- 'M5: back M3' — comes back to the matter begun at M3 after other matters came between;\n"
        "- 'M5: split: Leave the report - new (break): report put off; We will use PostgreSQL - "
        "back M2; and the login page - same M3' — when one message takes up several matters, name "
        "each part by its first few words (a brief aside inside a multi-part message is not "
        "marked '(break)').\n"
        "Note: mark 'same M3' ONLY when the message is completing the exact same specific point "
        "or direct Q&A of M3; whenever advancing within the same episode to a new distinct claim, "
        "reason, emotional reaction, or action turn, mark 'new' (not 'new (break)', and link with "
        "after) so the stretch layer can project the episode's progression; mark 'new (break)' "
        "only when leaving the episode for another matter. Returning after other points came "
        "between is always 'back', never merged across intervening points. Assistant messages go "
        "with the person's message they answer. No brackets.\n"
        "Then write a line JSON: followed by only a valid JSON array (no ASCII double quotes "
        "inside strings). Each point in ANALYSIS is exactly one SB:\n"
        "- A 'new' or 'new (break)' line and its contiguous 'same' lines form one single SB, its "
        "turns covering all of them and its text stating the complete understanding of that "
        'minimal semantic unit; a \'new (break)\' SB adds "break":true;\n'
        "- Every 'back M3' line (including any 'back M3' part inside a split line) starts a new "
        "SB of its own (keeping each SB contiguous, never merged back into M3's earlier SB), with "
        "after naming M3's SB;\n"
        '- Each part of a split message goes to the SB of its own point, using separate "from" '
        'and "to" JSON fields when slicing an unnumbered message:\n'
        '[{{"turns":"M1-M3","text":"The person questions viewing fees and two-sided agency '
        'monopoly fees while willing to pay for real service, and Peer replies.",'
        '"matter":"Questions viewing fees and real-estate agency information-monopoly double '
        'charging while willing to pay for actual service",'
        '"logic":"Rejects two-sided rent extraction based solely on information-channel monopoly '
        'without value-add, while willing to pay for genuine execution service",'
        '"when":"before","status":"confirmed",'
        '"standing":false,"after":["N2"]}},\n'
        ' {{"turns":"M7,M8.1-M8.4","from":"Leave the report","to":"until next week",'
        '"text":"The person decides to defer the report until next week, the assistant confirms.",'
        '"matter":"Defers modifying the report until next week","logic":null,'
        '"when":"before","status":"confirmed","standing":false,"break":true}},\n'
        ' {{"turns":"M9-M10","text":"The person returns to ask about database index progress, '
        'the assistant gives completion status.","matter":"Checks database index progress and '
        'confirms it is built","logic":null,"when":"before",'
        '"status":"confirmed","standing":false,"after":["b1"]}}]\n'
        "(Omit after when none; set logic to null or omit when purely concrete; omit break when "
        'false; an SB whose message holds pasted text adds "pasted":"M3.2-M3.4".)\n'
        "After the JSON write a line STOP: M<k>, the last message you compiled.\n"
        "\n"
        "STEPS (earlier steps to link to, not compiled; they may come from other sessions or "
        "other agents):\n"
        "{steps}\n"
        "\n"
        "CONTEXT (earlier messages, for understanding only, not compiled):\n"
        "{context}\n"
        "\n"
        "NEW:\n"
        "{new}"
    ),
}

# The chat scene's step 1: about how many SBs one answer holds. Past its usual length the model
# compresses (a 92-sentence message taken by one SB, dropped words) instead of stopping, so it is
# told to stop where its SBs close; the rest opens the next window. A property of the compiler
# model (DeepSeek v4 answers run to about 7k tokens), not of the data.
ANSWER_SBS = 60
_STOP = re.compile(r"STOP:\s*M(\d+)")


def stop_at(text: str, n: int) -> int:
    """How many NEW messages the answer compiled (its STOP line; all of them when it has none)."""
    found = _STOP.findall(text)
    return min(max(int(found[-1]), 1), n) if found else n


def compiled_before(sbs: list[dict], done: int) -> list[dict]:
    """The SBs whose words all come before NEW message ``done`` (the answer stopped there); an SB
    built on one left out builds on nothing here. Its b links are renumbered to the kept order;
    one pointing at an SB left out is dropped (N links to earlier steps stay)."""
    keep = [b for b in sbs if all(i < done for i in b["sources"])]
    index = {id(b): n for n, b in enumerate(keep)}
    return [
        {
            **b,
            "under": index.get(id(sbs[b["under"]])) if b.get("under") is not None else None,
            **{
                field: [
                    ref if ref[0] == "N" else f"b{index[id(sbs[int(ref[1:]) - 1])] + 1}"
                    for ref in b.get(field, [])
                    if ref[0] == "N" or id(sbs[int(ref[1:]) - 1]) in index
                ]
                for field in _REF_FIELDS
                if field in b
            },
        }
        for b in keep
    ]



# STEP1_TOPIC's rule 8 with block numbers (compile_input.blocks; docs/LCE_DESIGN.md 5.5): an SB is
# compiled from these words, so it says which blocks of a message it comes from
TOPIC_BLOCKS_RULE = {
    "zh": (
        '8. turns 写这件事来自原文的哪些块。消息没有分段编号的，写消息（"M3"、"M3-M20"）；'
        '消息分成了编号的段（M3.1、M3.2……）的，只写和这件事有关的那几段（"M3.2-M3.5"，或者 '
        '"M3.1,M3.4"），可以和别的消息连着写（"M3.2-M3.5,M4,M5.1"）；代码段可以写到行'
        '（"M3.4:5-18"）。只有整条消息的每一段都和这件事有关，才写整条。同一条消息的不同段可以'
        "属于不同的 SB。段的内容可能只显示了开头，按开头判断它讲什么。"
        "若某条未分段的消息在中途拆成几件事（拆行），为该部分另加 JSON 字段 "
        '"from"（照原文抄开头几个词）和 "to"（照原文抄结尾几个词），'
        "不要把 from/to 写进 turns 字符串里；"
        "整条归同一件事或已用段号（M3.2）指明的，不写 from 和 to。\n"
    ),
    "en": (
        '8. turns: the blocks of the raw text the thing comes from. A message without numbered '
        'paragraphs is written whole ("M3", "M3-M20"); a message shown in numbered paragraphs (M3'
        '.1, M3.2 ...) by only the paragraphs on this thing ("M3.2-M3.5", or "M3.1,M3.4"), which '
        'can run on with other messages ("M3.2-M3.5,M4,M5.1"); a code paragraph can go down to '
        'its lines ("M3.4:5-18"). Write a message whole only when every paragraph of it is on '
        "this thing. Different paragraphs of one message can belong to different SBs. A "
        "paragraph may show only its beginning: judge what it is about from that. "
        "When an unnumbered message is split across several matters (a split line), add separate "
        'JSON fields "from" (copying its exact first few words) and "to" (its last few words) — '
        "never inside the turns string; "
        "omit from and to when taking the whole message or numbered paragraphs (M3.2).\n"
    ),
}
# rule 8 only: rule 9 (the links, user 11-11) follows it and stays
_TOPIC_RULE_8 = re.compile(r"8\. turns.*?\n(?=9\. |\n## )", re.S)


_INTERLEAVED_NOTE = {
    "zh": (
        "\n## 多人对话与交错话题补充\n"
        "- 消息头标着「人」的是记录本人，主语一律写「人」（绝不写说话者 A）；"
        "其他带名字的参与者按其名字写，"
        "写出对方围绕这一点的主要观点、回应或决定（不按 AI 助手压缩）。\n"
        "- 多人即时聊天常有两件事在相邻几条里交错穿插（如 M1 问 A、M2 提 B、M3 答 A、M6 答 B）："
        "同一窗口内短暂穿插但仍在补完同一个具体点，或针对同一判断紧接着给出的一句直接附和／保留／反驳，"
        "ANALYSIS 标「同 M1」，并在 JSON 里合进那一点的同一个 SB"
        '（turns 可写不连续范围，如 "M1,M3-M5"）；若在同一桩事件里推进到了新的独立论点、'
        "展开新案例经历、新的原因解释、情绪转折或行动抉择，则标「新」（不标「（断）」）"
        "另起 SB 并用 after 连回上一步；离开这桩事件转入另一件事才标「新（断）」。\n"
    ),
    "en": (
        "\n## Multi-person and interleaved chat note\n"
        '- Messages labeled "Person" are the owner — always write "The person" '
        '(never "Speaker A"); '
        "write other named participants by their names with their relevant points, replies, or "
        "decisions (do not compress them like an AI assistant).\n"
        "- Instant messaging often interleaves two points across nearby turns (e.g. M1 asks A, "
        'M2 raises B, M3 answers A, M6 answers B): mark brief same-window turns completing the '
        'exact same point as "same M1" and merge them into one SB in JSON (turns may list '
        'non-contiguous ranges like "M1,M3-M5"); when advancing within the same episode to a new '
        'distinct argument, reason, reaction, or turn, mark "new" (without "(break)") and link via '
        'after; mark "new (break)" only when leaving the episode for another matter.\n'
    ),
}


def step1_prompt_topic(
    lang: str,
    new: list[dict],
    context: list[dict],
    blocks: bool = False,
    steps: list[str] | None = None,
    *,
    interleaved: bool = False,
    compile_profile: str | CompileProfile | None = None,
) -> str:
    """The chat scene's step 1 (STEP1_TOPIC): NEW messages are M1, M2 ... in order. ``blocks``:
    it asks for block numbers. ``steps``: the earlier steps it may link to (STEPS, N1 ... in
    order, one line each: id, where and when, the step's text), "" shown as none."""
    order = list(dict.fromkeys(m.get("session") for m in [*context, *new]))
    tag = (
        (lambda m: f" {SESSION[lang]}{chr(65 + order.index(m.get('session')) % 26)}")
        if len(order) > 1
        else (lambda m: "")
    )
    template = STEP1_TOPIC[lang]
    if blocks:
        template = _TOPIC_RULE_8.sub(lambda _: TOPIC_BLOCKS_RULE[lang], template)
    if interleaved:
        marker = "\nSTEPS"
        template = template.replace(marker, _INTERLEAVED_NOTE[lang] + marker, 1)
    prof = _resolve_profile_enum(compile_profile)
    if prof == CompileProfile.WORK:
        template = template.replace("\nSTEPS", WORK_PROFILE_NOTE[lang] + "\nSTEPS", 1)
    elif prof == CompileProfile.COMPANION:
        template = template.replace("\nSTEPS", COMPANION_PROFILE_NOTE[lang] + "\nSTEPS", 1)
    return template.format(
        settlement_rule=SETTLEMENT_RULE[lang],
        cap=ANSWER_SBS,
        steps="\n".join(steps or []) or "-",
        context="\n".join(_line(lang, "", m, 600, tag(m)).replace("[ ", "[", 1) for m in context)
        or "-",
        new="\n".join(_numbered(lang, f"M{i + 1}", m, tag(m)) for i, m in enumerate(new)),
    )


_LINES = re.compile(r"M(\d+)\.(\d+):(\d+)(?:\s*[-–~～至]\s*(\d+))?")
_TURN = re.compile(r"M(\d+)(?:\.(\d+))?(?:\s*[-–~～至]\s*(M?)(\d+)(?:\.(\d+))?)?")


def span_key(item) -> tuple:
    """Order of span items: a paragraph number k, or (k, first line, last line) of a code
    paragraph."""
    return (item, 0) if isinstance(item, int) else (item[0], item[1])


def _turns(value: str, n: int, paras: list[int]) -> tuple[set[int], dict[int, set]]:
    """Messages (0-based) a turns value covers, and for those it covers only in part, the
    paragraphs (1-based) or (paragraph, first line, last line) of a code paragraph: "M3", "M3-M7",
    "M3.2", "M3.2-M3.5", "M3.2-5", "M3.2-M5.1", "M3.4:5-18"."""
    whole: set[int] = set()
    part: dict[int, set] = {}
    for a, k, lo, hi in _LINES.findall(value):
        i, k, lo = int(a), int(k), int(lo)
        if 1 <= i <= n and 1 <= k <= paras[i - 1]:
            part.setdefault(i - 1, set()).add((k, lo, max(lo, int(hi or lo))))
    value = _LINES.sub(" ", value)
    for a, ap, bm, b, bp in _TURN.findall(value):
        if b and ap and not bm and not bp:  # M3.2-5: paragraphs of one message
            lo, hi, lo_p, hi_p = int(a), int(a), int(ap), int(b)
        else:
            lo, hi = int(a), int(b or a)
            lo_p, hi_p = (
                (int(ap) if ap else 0),
                (int(bp) if bp else (int(ap) if ap and not b else 0)),
            )
            if lo > hi:
                lo, hi, lo_p, hi_p = hi, lo, 0, 0
        for i in range(max(lo, 1), min(hi, n) + 1):
            count = paras[i - 1]
            start = lo_p if i == lo and lo_p else 1
            end = min(hi_p if i == hi and hi_p else count, count)
            if start <= 1 and end >= count:
                whole.add(i - 1)
            elif start <= end:
                part.setdefault(i - 1, set()).update(range(start, end + 1))
    return whole | set(part), {i: p for i, p in part.items() if i not in whole}



STATUS = ("confirmed", "likely", "negated", "unknown")


def extract_after_json(text: str) -> list:
    """The array after the last "JSON:" line, else after the last ```json fence (the ANALYSIS
    before it may hold brackets)."""
    for mark in ("JSON:", "```json"):
        if mark in text:
            return extract_json_array(text[text.rfind(mark) :])
    return extract_json_array(text)


def past_as_said(when: str, status: str) -> bool:
    """Which side of the terminator a thing is on as said (docs/LCE_FROZEN.md 3): what ``when``
    says, not how sure it is. Said of the past (before) it is on the past side whatever the
    status: unknown is neutral (not settled by the words), not "still to come"; asking has been
    done, "it did not happen" is a fact too. Said of what is ahead (after) it is still open,
    unless it was called off: calling it off is a decision already made. With no ``when``
    (older answers), as before: only what is confirmed."""
    when, status = when.strip().lower(), status.strip().lower()
    if when.startswith("before"):
        return True
    if when.startswith("after"):
        return status == "negated"
    return status == "confirmed"


def _stamp(x: dict) -> str:
    status = str(x.get("status") or "unknown").strip().lower()
    when = str(x.get("when") or "").strip()
    return f"[{status if status in STATUS else 'unknown'}{'; ' + when if when else ''}]"


def _fragments(texts, idxs, items: dict, first, last) -> tuple[dict, int]:
    """{message: [[start, end], ...] or None (whole)} for the messages idxs: the copied words when
    they are found, else the numbered paragraphs or lines; and 1 when copied words were not
    found."""
    found, out = False, {}
    for i in sorted(idxs):
        if first and (span := anchor(texts[i], first, last)) is not None:
            out[i], found = [span], True
        elif i in items:
            out[i] = item_spans(texts[i], items[i])
        else:
            out[i] = None
    if found:  # the words were found: other messages only where numbers point into them
        out = {i: p for i, p in out.items() if p is not None}
    return out, int(bool(first) and not found)


def parse_after(value, n_steps: int, at: int, invalid: list | None = None) -> list[str]:
    """One SB's links as step 1 wrote them (design 4.2, user 11-11): only refs to an earlier
    place - "N<k>" of STEPS (1 <= k <= n_steps) or "b<k>" of an SB earlier in this output
    (1 <= k < at, its 1-based place in the compiled order). Everything else is dropped and
    recorded in ``invalid`` (a later or unknown ref cannot make a cycle, and nothing is linked
    by default)."""
    out: list[str] = []
    for item in value if isinstance(value, list) else ([value] if value else []):
        ref = str(item).strip()
        limit = n_steps if ref.startswith("N") else at - 1
        digits = ref[1:].lstrip("0")
        if (ref[:1] in ("N", "b") and digits.isascii() and digits.isdecimal()
                and len(digits) <= len(str(limit)) and int(digits) <= limit):
            ref = ref[0] + digits
            if ref not in out:
                out.append(ref)
        elif invalid is not None:
            invalid.append(ref)
    return out


def _order_step_refs(out, kept, n_steps, invalid):
    """Resolve the model's JSON positions to retained blocks in chronological order."""
    out.sort(key=lambda b: (b["sources"][-1], b["sources"][0]))
    index = {id(sb): i for i, sb in enumerate(out)}
    for at, sb in kept.items():
        own = index[id(sb)]
        for field in _REF_FIELDS:
            refs = []
            for ref in parse_after(sb.get(field), n_steps, at + 1, invalid):
                if ref.startswith("b"):
                    j = int(ref[1:]) - 1
                    target = index[id(kept[j])] if j in kept else None
                    if target is None or target >= own:
                        if invalid is not None:
                            invalid.append(ref)
                        continue
                    ref = f"b{target + 1}"
                refs.append(ref)
            sb[field] = refs
    return index


_ANALYSIS_M_LINE = re.compile(r"^\s*M(\d+)\s*[：:]\s*(.*)$")
_BREAK_TAG_RE = re.compile(r"(?:新\s*[（(]\s*断\s*[)）]|new\s*\(\s*break\s*\))", re.I)
_SPLIT_TAG_RE = re.compile(r"^(?:拆|split)\s*[：:]?", re.I)
_SAME_TAG_RE = re.compile(r"^(?:同|same)\s*M(\d+)\b", re.I)
_NEW_OR_BACK_RE = re.compile(r"^(?:新|回|new|back)\b", re.I)


def extract_analysis_break_ms(raw_answer: str) -> set[int]:
    """0-based material message indexes marked `新（断）` / `new (break)` in ANALYSIS
    (excluding split lines where each sub-SB carries its own JSON `break` flag)."""
    j_pos = raw_answer.find("JSON:")
    analysis = raw_answer[:j_pos] if j_pos >= 0 else raw_answer
    out: set[int] = set()
    for ln in analysis.splitlines():
        m = _ANALYSIS_M_LINE.match(ln.strip().lstrip("-* "))
        if m:
            rest = m.group(2).strip()
            if not _SPLIT_TAG_RE.match(rest) and _BREAK_TAG_RE.search(rest):
                out.add(int(m.group(1)) - 1)
    return out


def extract_analysis_same_merges(
    raw_answer: str, *, interleaved: bool = False
) -> list[tuple[int, int]]:
    """Return (anchor_idx, follow_idx) 0-based message pairs marked `同 M<k>` / `same M<k>`.
    When ``interleaved`` is True, `same M<k>` may cross a brief intervening matter in the window."""
    j_pos = raw_answer.find("JSON:")
    analysis = raw_answer[:j_pos] if j_pos >= 0 else raw_answer
    out: list[tuple[int, int]] = []
    active_group: set[int] = set()
    active_anchor: int | None = None
    matter_of: dict[int, int] = {}
    for ln in analysis.splitlines():
        m = _ANALYSIS_M_LINE.match(ln.strip().lstrip("-* "))
        if not m:
            continue
        idx = int(m.group(1)) - 1
        rest = m.group(2).strip()
        if _SPLIT_TAG_RE.match(rest):
            active_group = set()
            active_anchor = None
            continue
        sm = _SAME_TAG_RE.match(rest)
        if sm:
            target = int(sm.group(1)) - 1
            if interleaved and target in matter_of and idx > target:
                anchor_i = matter_of[target]
                out.append((anchor_i, idx))
                matter_of[idx] = anchor_i
            elif active_anchor is not None and target in active_group and idx > target:
                out.append((active_anchor, idx))
                active_group.add(idx)
                matter_of[idx] = active_anchor
            else:
                active_group = set()
                active_anchor = None
            continue
        if _NEW_OR_BACK_RE.match(rest):
            active_anchor = idx
            active_group = {idx}
            matter_of[idx] = idx
    return out


def _guard_sources(sbs: list[dict], roles: list[str], trimmed: list[dict] | None = None) -> None:
    """Guard A: trim out-of-turn spillover or non-contiguous cross-turn merges."""
    n = len(roles)
    for sb in sbs:
        p_msgs = [i for i in sb["sources"] if 0 <= i < n and roles[i] == "user"]
        if not p_msgs:
            continue
        other_users = {
            i
            for b in sbs
            if b is not sb
            for i in b["sources"]
            if 0 <= i < n and roles[i] == "user"
        }
        cutoff: int | None = None
        reason = ""
        for u_prev, u_next in zip(p_msgs, p_msgs[1:], strict=False):
            mid = next(
                (m for m in range(u_prev + 1, u_next) if roles[m] == "user" and m in other_users),
                None,
            )
            if mid is not None:
                cutoff, reason = mid, "non_contiguous"
                break
        if cutoff is None:
            next_u = next((k for k in range(p_msgs[-1] + 1, n) if roles[k] == "user"), None)
            if next_u is not None and any(i >= next_u for i in sb["sources"]):
                cutoff, reason = next_u, "outside_turn"
        if cutoff is None:
            continue
        removed = [i for i in sb["sources"] if i >= cutoff]
        kept_srcs = [i for i in sb["sources"] if i < cutoff]
        if not removed or not kept_srcs:
            continue
        if trimmed is None:
            raise ValueError("SB crosses another turn; split and rewrite it from its own sources")
        sb["sources"] = kept_srcs
        for i in removed:
            sb["spans"].pop(i, None)
            sb["pointers"]["own"].pop(i, None)
            if "pasted" in sb["pointers"]:
                sb["pointers"]["pasted"].pop(i, None)
        if "pasted" in sb["pointers"] and not sb["pointers"]["pasted"]:
            del sb["pointers"]["pasted"]
        trimmed.append({
            "trimmed": removed, "retained": kept_srcs, "reason": reason,
            "text": sb["situation"].rsplit(" [", 1)[0],
        })


def _derive_holder(
    sorted_sources: list[int],
    roles: list[str],
    speakers: list[str],
    mine: dict[int, object],
    pasted: dict[int, object],
    texts: list[str] | None,
) -> str:
    """Deterministically derive holder from physical roles/speakers when omitted by the model."""
    user_srcs = [i for i in sorted_sources if roles[i] == "user"]
    if user_srcs:
        has_own_user = False
        for i in user_srcs:
            if i not in pasted:
                has_own_user = True
                break
            p_sp = pasted[i]
            m_sp = mine.get(i)
            if texts and 0 <= i < len(texts):
                own_sp = [[0, len(texts[i])]] if m_sp is None else m_sp
                if own_sp and _without(own_sp, p_sp, texts[i]):
                    has_own_user = True
                    break
            elif p_sp is not None and m_sp != p_sp:
                has_own_user = True
                break
        if has_own_user:
            return "self"
    if any(is_human_peer(roles[i], speakers[i]) for i in sorted_sources):
        return "peer"
    if all(roles[i] == "assistant" and not speakers[i] for i in sorted_sources):
        return "assistant"
    if user_srcs:
        return "other"
    return ""


def parse_step1_chat(
    data: object,
    roles: list[str],
    paras: list[int] | None = None,
    texts: list[str] | None = None,
    n_steps: int = 0,
    invalid: list | None = None,
    analysis_breaks: set[int] | None = None,
    trimmed: list[dict] | None = None,
    *,
    speakers: Sequence[str] | None = None,
    interleaved: bool = False,
) -> list[dict]:
    """SBs of the chat step 1 (STEP1_CHAT) as parse_step1_slim4 gives them, nested ones (next)
    unfolded: "situation" is the text and its [status; when]; "under" the SB of this window it
    builds on (after sorting), None for none. Sources: its turns; "pointers": the fragment of the
    words of each message it comes from (character spans when texts are given), None for whole.
    "after": the earlier steps it links to (design 4.2, user 11-11): N refs of STEPS and b refs
    naming an earlier SB of the JSON as written (renumbered to the compiled order); an SB with no
    links has none - nothing is joined to its neighbour by default."""
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), None)
    if not isinstance(data, list):
        raise ValueError("expected a JSON array of SBs")
    n = len(roles)
    paras = paras or [1] * n
    flat: list[tuple[dict, int | None]] = []  # (SB, position of the SB it builds on)

    def unfold(items, parent: int | None) -> None:
        for x in items if isinstance(items, list) else []:
            if isinstance(x, dict):
                flat.append((x, parent))
                unfold(x.get("next"), len(flat) - 1)

    unfold(data, None)
    kept: dict[int, dict] = {}
    out = []
    for at, (b, _) in enumerate(flat):
        text = str(b.get("text") or b.get("summary") or "").strip()
        sources, own = _turns(str(b.get("turns") or ""), n, paras)
        if not text or not sources:
            continue
        missed = 0
        if texts:
            mine, missed = _fragments(texts, sources, own, b.get("from"), b.get("to"))
        else:
            mine = {i: sorted(own[i], key=span_key) if i in own else None for i in sources}
        # the paragraphs of its messages that are pasted text, not the person's own words (rule 4;
        # user 11-13: told apart before deciding what the readout is given)
        p_sources, p_own = _turns(str(b.get("pasted") or ""), n, paras)
        pasted = {
            i: (
                (item_spans(texts[i], p_own[i]) if i in p_own else [[0, len(texts[i])]])
                if texts
                else (sorted(p_own[i], key=span_key) if i in p_own else None)
            )
            for i in sorted(p_sources & sources)
        }
        status = str(b.get("status") or "").strip().lower()
        when = str(b.get("when") or "").strip().lower()
        spks = list(speakers) if speakers is not None else [""] * n
        if (
            status == "confirmed"
            and not when.startswith("before")
            and all(roles[i] == "assistant" and not spks[i] for i in sources)
        ):
            # what the person is told does not hold by being said (design 1.2): only the person's
            # later words settle it. The assistant reporting what it has already done or found
            # (before) stays confirmed (user 11-09); readout still marks it as the agent's word
            b, status = {**b, "status": "unknown"}, "unknown"
        sorted_sources = sorted(sources)
        first_person_m = next(
            (mi for mi in sorted_sources if roles[mi] == "user"),
            sorted_sources[0],
        )
        is_brk = bool(
            b.get("break") is True
            or str(b.get("break")).lower() == "true"
            or first_person_m in (analysis_breaks or set())
        )
        matter = _clean_optional_field(b.get("matter"))
        logic = _clean_optional_field(b.get("logic"))
        raw_holder = str(b.get("holder") or "").strip().lower()
        holder = (
            raw_holder
            if raw_holder in HOLD_KINDS
            else _derive_holder(sorted_sources, roles, spks, mine, pasted, texts)
        )
        raw_stance = str(b.get("stance") or "").strip().lower()
        stance = raw_stance if raw_stance in STANCE_KINDS else ""
        u_raw_texts = (
            [texts[i] for i in sorted_sources if roles[i] == "user" and 0 <= i < len(texts)]
            if texts
            else ()
        )
        eff_holder = raw_holder or holder
        can_mut = _allows_relation_mutation(eff_holder, raw_stance, text, u_raw_texts)
        can_fgt = _allows_relation_mutation(
            eff_holder, raw_stance, text, u_raw_texts, allow_polite_forget=True
        )
        out.append(
            {
                "sources": sorted_sources,
                "spans": {i: sorted(p, key=span_key) for i, p in own.items()},
                "situation": f"{text} {_stamp(b)}",
                "move": "",
                "matter": matter,
                "logic": logic,
                "holder": holder,
                "stance": stance,
                "pointers": {
                    "own": mine,
                    "parts": [],
                    **({"chars": True, "missed": missed} if texts else {}),
                    **({"pasted": pasted} if pasted else {}),
                },
                "happened": past_as_said(when, status),
                "standing": b.get("standing") is True or str(b.get("standing")).lower() == "true",
                "break": is_brk,
                "unresolved": None,
                "after": b.get("after"),  # raw refs; checked once the order is settled
                "settles": b.get("settles") if can_mut else (),
                "updates": b.get("updates") if can_mut else (),
                "contradicts": b.get("contradicts") if can_mut else (),
                "forgets": b.get("forgets") if can_fgt else (),
            }
        )
        kept[at] = out[-1]
    if not interleaved:
        _guard_sources(out, roles, trimmed)
    index = _order_step_refs(out, kept, n_steps, invalid)
    for at, sb in kept.items():
        parent = flat[at][1]
        while parent is not None and parent not in kept:  # an SB dropped: the one it built on
            parent = flat[parent][1]
        sb["under"] = None if parent is None else index[id(kept[parent])]
    if texts:  # an SB's own words: its fragment without the words of what branches from it there
        for sb in out:
            for kid in (k for k in out if k.get("under") is not None and out[k["under"]] is sb):
                for i, spans in kid["pointers"]["own"].items():
                    mine = sb["pointers"]["own"]
                    if i not in mine or spans is None:
                        continue
                    own = [[0, len(texts[i])]] if mine[i] is None else mine[i]
                    left = _without(own, spans, texts[i])
                    if left:
                        mine[i] = left
        _own_code(out, roles, texts)
        _cut_clean(out, texts, roles)
    for sb in out:
        has_human_own = any(
            roles[i] == "user" and spans != [] for i, spans in sb["pointers"]["own"].items()
        )
        if not has_human_own:
            for field in ("settles", "updates", "contradicts", "forgets"):
                if sb.get(field):
                    sb[field] = []
    return out


def extract_step1_chat(
    raw_answer: str,
    roles: list[str],
    paras: list[int] | None = None,
    texts: list[str] | None = None,
    n_steps: int = 0,
    invalid: list | None = None,
    trimmed: list[dict] | None = None,
    *,
    speakers: Sequence[str] | None = None,
    interleaved: bool = False,
) -> list[dict]:
    """Parse raw Step 1 chat output (ANALYSIS + JSON + optional STOP), applying deterministic
    ANALYSIS breakpoint propagation."""
    data = extract_after_json(raw_answer.split("STOP:")[0])
    analysis_breaks = extract_analysis_break_ms(raw_answer)
    return parse_step1_chat(
        data,
        roles,
        paras,
        texts,
        n_steps=n_steps,
        invalid=invalid,
        analysis_breaks=analysis_breaks,
        trimmed=trimmed,
        speakers=speakers,
        interleaved=interleaved,
    )


def _cut_clean(sbs: list[dict], texts: list[str], roles: list[str] | None = None) -> None:
    """Cutting the SBs cuts the raw text (design 5.5, user 11-13): of a message several SBs come
    from, an SB that names it whole keeps what the others do not point to, so each piece of the
    message has its own SB. Where nothing is left for it (the others cover the message), it
    stays on the whole message: that piece is truly shared.

    Guard B: when a person's message is split into >=2 sub-SBs and the immediately following
    multi-paragraph assistant reply is pointed to whole (no paragraph numbers) by >=2 of those
    sub-SBs, do not claim the whole shared reply as exclusive evidence for each sub-SB."""
    for i, text in enumerate(texts):
        mine = [b for b in sbs if i in b["pointers"]["own"]]
        # an SB whose copied words were not found (missed) is on the whole message because its
        # place in it is unknown: the rest is not its piece
        whole = [
            b
            for b in mine
            if b["pointers"]["own"][i] is None and not b["pointers"].get("missed")
        ]
        parts = [s for b in mine for s in (b["pointers"]["own"][i] or ())]
        if not whole or not parts:
            continue
        left = _without([[0, len(text)]], parts, text)
        if left:
            for b in whole:
                b["pointers"]["own"][i] = [list(x) for x in left]
    if roles:
        n = len(roles)
        for m_user in range(n):
            if roles[m_user] != "user":
                continue
            sub_sbs = [b for b in sbs if m_user in b["sources"]]
            if len(sub_sbs) < 2:
                continue
            next_u = next((k for k in range(m_user + 1, n) if roles[k] == "user"), n)
            for m_ast in range(m_user + 1, min(next_u, len(texts))):
                if roles[m_ast] != "assistant" or len(paragraphs(texts[m_ast])) < 2:
                    continue
                shared_whole = [
                    b
                    for b in sub_sbs
                    if m_ast in b["sources"] and b["pointers"]["own"].get(m_ast) is None
                ]
                if len(shared_whole) >= 2:
                    for b in shared_whole:
                        b["pointers"]["own"][m_ast] = []


def _own_code(sbs: list[dict], roles: list[str], texts: list[str]) -> None:
    """Code the person pastes stays in the raw text (rule 4), so the raw index must reach it: a
    code paragraph of the person's message that no SB points to goes with the SB of that message
    whose words come right before it (the one that brings it in), else the first after it."""
    for i, (role, text) in enumerate(zip(roles, texts, strict=False)):
        mine = [b for b in sbs if b["pointers"]["own"].get(i)]  # SBs with fragments in this message
        if role != "user" or not mine:
            continue
        for (s, e), p in zip(piece_spans(text), paragraphs(text), strict=False):
            if not is_code(p) or any(
                a < e and s < z for b in mine for a, z in b["pointers"]["own"][i]
            ):
                continue
            ends = {
                id(b): max((z for _, z in b["pointers"]["own"][i] if z <= s), default=-1)
                for b in mine
            }
            to = (
                max(mine, key=lambda b: ends[id(b)])
                if max(ends.values()) >= 0
                else min(mine, key=lambda b: b["pointers"]["own"][i][0][0])
            )
            to["pointers"]["own"][i] = sorted([*to["pointers"]["own"][i], [s, e]])


def _without(spans: list, cut: list, text: str) -> list[list[int]]:
    """The character spans with the spans ``cut`` taken out, pieces holding only blanks or
    punctuation dropped."""
    out = []
    for s, e in spans:
        pieces = [[s, e]]
        for c, d in cut:
            pieces = [
                p
                for a, b in pieces
                for p in ([[a, min(b, c)]] if a < c else []) + ([[max(a, d), b]] if b > d else [])
            ]
        out += [p for p in pieces if any(ch.isalnum() for ch in text[p[0] : p[1]])]
    return out


def coverage_gaps(
    sbs: list[dict], roles: list[str], texts: list[str], words: int = 8, cjk_chars: int = 4
) -> list[tuple[int, int, int]]:
    """Unassigned whole utterances and substantive fragment gaps, in raw character offsets."""
    out = []
    for i, (role, text) in enumerate(zip(roles, texts, strict=False)):
        if role != "user":
            continue
        cov = [False] * len(text)
        for b in sbs:
            ptr = b["pointers"]
            for spans in (ptr["own"], ptr.get("pasted", {})):
                if i not in spans:
                    continue
                for s, e in [(0, len(text))] if spans[i] is None else spans[i]:
                    cov[s:e] = [True] * (max(0, min(e, len(text)) - s))
        whole = not any(cov)
        start = None
        for k, done in enumerate([*cov, True]):
            if not done and start is None:
                start = k
            elif done and start is not None:
                stretch = text[start:k].strip()
                if any(c.isalnum() for c in stretch) and (
                    whole
                    or len(re.findall(r"[\u3400-\u9fff\uf900-\ufaff]", stretch)) >= cjk_chars
                    or len(stretch.split()) >= words
                ):
                    out.append((i, start, k))
                start = None
    return out


def uncovered(
    sbs: list[dict], roles: list[str], texts: list[str], words: int = 8, cjk_chars: int = 4
) -> list[tuple[int, str]]:
    gaps = coverage_gaps(sbs, roles, texts, words, cjk_chars)
    return [(i, texts[i][s:e].strip()) for i, s, e in gaps]


def check_step1_chat(
    data: object,
    roles: list[str],
    paras: list[int] | None = None,
    texts: list[str] | None = None,
    done: int | None = None,
    required_sources: set[int] | None = None,
    *,
    sessions: list[str] | None = None,
    rejected_claims: set[str] | None = None,
    analysis_same: Sequence[tuple[int, int]] | None = None,
    speakers: Sequence[str] | None = None,
    interleaved: bool = False,
    compile_profile: str | CompileProfile | None = None,
) -> None:
    """A broken answer (seen: one item and done) leaves most of the person's messages without an SB
    and never reaches the last message before its stop: ask again. Only the messages before the
    answer's stop (``done``) count: the rest open the next window. Material the person pasted (a
    rulebook or a thread, around their question) may have no SB while the question and the answer
    have one; an empty answer means nothing here to compile (a machine log): the raw text stays,
    nothing is asked again (2026-10-31, CL-Bench)."""
    if data == [] and not required_sources:
        return
    trimmed: list[dict] = []
    sbs = parse_step1_chat(
        data,
        roles,
        paras,
        texts,
        trimmed=trimmed,
        speakers=speakers,
        interleaved=interleaved,
    )
    if trimmed:
        touched = {i for t in trimmed for i in (*t["retained"], *t["trimmed"])}
        if required_sources is not None:
            required_sources.update(i for i in touched if roles[i] == "user")
        if rejected_claims is not None:
            rejected_claims.update(t["text"] for t in trimmed)
        names = ", ".join(f"M{i + 1}" for i in sorted(touched))
        raise ValueError(
            f"Cross-turn SB at {names}. Split it and rewrite each SB only from its own "
            "turn(s); give each affected user message its own evidence."
        )
    if done is not None and done < len(roles):
        sbs = compiled_before(sbs, done)
    if sessions is not None:
        for sb in sbs:
            if len({sessions[i] for i in sb["sources"]}) > 1:
                if required_sources is not None:
                    required_sources.update(i for i in sb["sources"] if roles[i] == "user")
                if rejected_claims is not None:
                    rejected_claims.add(sb["situation"].rsplit(" [", 1)[0])
                raise ValueError("An SB crosses sessions. Compile each session's turns separately.")
    if rejected_claims:
        reused = next(
            (
                txt
                for sb in sbs
                if (txt := sb["situation"].rsplit(" [", 1)[0]) in rejected_claims
            ),
            None,
        )
        if reused is not None:
            raise ValueError(
                "Earlier mixed SB text was reused. Rewrite it from the corrected sources "
                f'(reused: "{reused[:80]}").'
            )
    if required_sources and texts:
        missing = {
            i for i, _, _ in coverage_gaps(sbs, roles[:done], texts[:done], words=3, cjk_chars=4)
            if i in required_sources
        }
        for sb in sbs:
            if sb["pointers"].get("missed"):
                missing.update(required_sources.intersection(sb["sources"]))
        if missing:
            names = ", ".join(f"M{i + 1}" for i in sorted(missing))
            raise ValueError(f"Corrected SBs still lack source spans for {names}")
    if analysis_same:
        limit = done if done is not None else len(roles)
        by_msg: dict[int, set[int]] = {}
        for idx, sb in enumerate(sbs):
            for s in sb["sources"]:
                by_msg.setdefault(s, set()).add(idx)
        unmerged: list[str] = []
        for anchor_i, follow_i in analysis_same:
            if anchor_i >= limit or follow_i >= limit:
                continue
            if sessions is not None and sessions[anchor_i] != sessions[follow_i]:
                continue
            a_sbs, f_sbs = by_msg.get(anchor_i), by_msg.get(follow_i)
            if a_sbs and f_sbs and not (a_sbs & f_sbs):
                unmerged.append(f"M{follow_i + 1}->M{anchor_i + 1}")
        if unmerged:
            pairs = ", ".join(unmerged[:5])
            raise ValueError(
                f"ANALYSIS marked contiguous same-matter follow-ups ({pairs}) that JSON split "
                "into separate SBs; merge each contiguous 'same' run into one SB."
            )
    people = [i for i, r in enumerate(roles[:done]) if r == "user"]
    covered = {i for b in sbs for i in b["sources"]}
    prof = _resolve_profile_enum(compile_profile)
    policy = PROFILE_POLICIES[prof]
    if prof == CompileProfile.LEGACY:
        if (
            len(people) >= 2
            and sum(i in covered for i in people) * 2 < len(people)
            and len(roles[:done]) - 1 not in covered
        ):
            covered_people = sum(i in covered for i in people)
            raise ValueError(
                f"SBs cover {covered_people} of the person's {len(people)} messages"
            )
        return
    if not policy.allow_zero_user_outcome_sb and people:
        spks = list(speakers) if speakers is not None else [""] * len(roles)
        for sb in sbs:
            if sb["sources"] and all(
                roles[i] == "assistant" and not spks[i] for i in sb["sources"]
            ):
                raise ValueError(
                    "Orphan 0-user pure-assistant SB is forbidden under companion profile"
                )
    if policy.min_user_span_coverage > 0.0 and people:
        substantive = [
            i for i in people
            if not texts or not _COMPANION_GREETING_RE.match((texts[i] or "").strip())
        ]
        if substantive:
            cov_ratio = sum(i in covered for i in substantive) / len(substantive)
            if cov_ratio < policy.min_user_span_coverage:
                covered_sub = sum(i in covered for i in substantive)
                min_pct = int(policy.min_user_span_coverage * 100)
                raise ValueError(
                    f"SBs cover {covered_sub} of {len(substantive)} "
                    f"substantive user messages ({cov_ratio:.0%} < {min_pct}%)"
                )
    if policy.enable_final_retry_numeric_scrub:
        raw_texts = [
            str(item.get("text", ""))
            for item in (data if isinstance(data, list) else [])
            if isinstance(item, dict)
        ]
        num_errs = find_forbidden_number_violations(
            raw_texts, technical=(prof == CompileProfile.WORK)
        )
        if num_errs:
            raise NumericOnlyViolation("; ".join(num_errs))


# one "key": "value" per line, the value copied from the raw text (code holds quotes the model
# leaves bare)
_FIELD = re.compile(r'^(\s*"[A-Za-z_]+":\s*")(.*)("\s*,?\s*)$')


def _escape_bare_quotes(text: str) -> str:
    def fix(line: str) -> str:
        m = _FIELD.match(line)
        return m[1] + re.sub(r'(?<!\\)"', r'\\"', m[2]) + m[3] if m else line

    return "\n".join(map(fix, text.split("\n")))


def extract_json_array(text: str) -> list:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("no JSON array in the output")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return json.loads(_escape_bare_quotes(text[start : end + 1]))



# --- step 2 ---------------------------------------------------------------------


# --- the stretch layer (docs/LCE_FROZEN.md, 2026-10-31) ---------------------------------------
# After a window's SBs, one call: the SBs in order cut into stretches (a stretch is the part of a
# Line cut where the talk leaves it), each closed one summarized once - cause, who, when, what,
# consequence - which helps retrieval and the local projection; and which steps still in progress
# these SBs settle (the terminator is the memory side's own: never shown to the answer model).
# The links between SBs are step 1's (user 11-11): the order inside a stretch is not a link, and
# "from" (an earlier stretch taken up again) is provenance of the summary, not an edge.
STRETCH = {
    "zh": (
        "下面是一段对话按顺序编出的 SB，每个带着它所在消息的时间范围：开头的 o1、o2……是上次还没"
        "收口的那一段，后面的 s1、s2……是这次新编的。把讲同一个话题的划成段，给已经收口的段写摘"
        "要。\n"
        "\n"
        "## 段是什么\n"
        "1. 段是一个事件或具体议题的发展顺序与转折投影：围绕同一桩事依次展开的那几个 SB"
        "（如事件的起因 → 各方反应与论点推进 → 现实阻碍与转折 → 当前决定或落点，"
        "或一件事自然引出紧邻的下一件小事）归在同一段。"
        "话题离开了这桩事，这一段就收口：转到另一桩独立事件（如更换了具体车源事件、换了另一个问题或任务）、"
        "或者开了新的会话、隔了很久。只是同属一个宽泛领域或大项目（如都和租房有关、都和编程有关），不算同一段。\n"
        "2. 段里的 SB 不必挨着：中间插进别的事，之后又回到原来的话题，前后是同一段（sbs 写 "
        "s1-s3,s5-s6）。和前后哪个话题都没有关系的 SB 不放进任何段，不要为了凑齐硬塞。一个 SB "
        "最多在一段里。段里的先后不代表 SB 之间有连线。\n"
        "3. o1、o2……是上一窗暂未收口的步骤：若仍在谈同一件事，合在同一段里（后续 s 接着谈就并入 "
        "o1-s...，后续 s 换题就把 o1-o... 单独收口写 summary）；若 o 内部已经换了独立话题，"
        "按真实换题处拆成多段并给已离开的前段写 summary，孤立无关的单块可省略，"
        "但不能把全部 o 漏掉。\n"
        "4. closed：话题已经离开这一段，填 true 并写摘要。只有到最后还在谈的那一段可以填 false，"
        "不写摘要，等它收口时再写。\n"
        "\n"
        "## 摘要怎么写\n"
        "5. summary 只给 closed 的段写（含 o 的段，摘要连 o 一起写），一到三句话，按顺序写五样："
        "前因（因为什么谈起来的；对话是突然开始的就写无）、谁、何时（这一段消息的时间范围，照 SB "
        "带的时间写，不推算；没有时间就不写）、发展与转折过程（这件事是怎么一步步推进、交锋或发生转折的）、"
        "后果。后果是这一段自己得到的结果：做成了什么、定了什么、停在哪里；之后谈了什么不写，那是下一段的前因。"
        "摘要比 SB 高一层，投影这一整桩事件的发展脉络与转折，不逐条抄各个 SB：不列举琐碎细目，"
        "不写数值、参数、版本、步骤、代码、清单。只有一种数值要写：它就是结果本身"
        "（分数提升了 30%），写最后的结果，不写起点和目标。\n"
        "6. from：某一段重新谈起 EARLIER 里以前某一段的事，from 填那一段的编号（T2）；前因里用话"
        "写明接着哪件事。摘要里不写 T、N、s、o 这些编号（读的人看不到它们）。\n"
        "7. settles：上面某个 SB（o 或 s）是人交代 IN PROGRESS 里某件还没发生的事有了下文：做完"
        "了、定了、取消了，或者改了（改期、改地方、换了做法），写 "
        '{{"o2": ["N1"], "s5": ["N2"]}}。同一件事才算，只是话题相近不算；只有人的话算，助手这么说'
        "不算，人只是再问一次也不算。\n"
        "\n"
        "只输出 JSON：\n"
        '{{"stretches":[{{"sbs":"o1-o2,s1-s2","from":null,"closed":true,'
        '"summary":"前因……，谁……，何时……，做了……，后果……"}},'
        '{{"sbs":"s5-s7","from":"T2","closed":false,"summary":""}}],'
        '"settles":{{"s6":["N1"]}}}}\n'
        "\n"
        "EARLIER（以前的段）：\n"
        "{earlier}\n"
        "\n"
        "IN PROGRESS（还在进行的事）：\n"
        "{progress}\n"
        "\n"
        "{boundaries}"
        "SBS：\n"
        "{sbs}"
    ),
    "en": (
        "Below are the SBs compiled from a conversation, in order, each with the time range of "
        "its messages: the first ones, o1, o2 ..., are the stretch left open last time; s1, "
        "s2 ... are the new ones. Put those on the same course into stretches, and summarize the "
        "closed ones.\n"
        "\n"
        "## What a stretch is\n"
        "1. A stretch is the SBs where the talk goes on along one matter: one thing leading to "
        "the next (breakfast -> eating habits -> preferences -> wanting egg tarts), the "
        "follow-ups and re-asks of one matter, matters that are alike taken one after another, "
        "are all in one stretch. When the talk leaves the matter the stretch closes: it turns to "
        "another matter that is not alike, or a new session starts, or after a long pause. Only "
        "being in the same broad field or project does not make matters alike.\n"
        "2. The SBs of a stretch need not be next to each other: when something else comes in "
        "between and the talk then returns to its matter, both parts are one stretch (sbs "
        "\"s1-s3,s5-s6\"). An SB that has nothing to do with the matters around it goes into no "
        "stretch: do not force it in to make the list complete. An SB is in one stretch at most. "
        "The order inside a stretch is not a link between its SBs.\n"
        "3. o1, o2 ... are the steps left unclosed from the previous window: if they are still on "
        "the same matter, keep them in one stretch (continue into o1-s... if the following s's "
        "continue it, or close o1-o... with a summary if the s's switch topics); if the o's "
        "themselves already switched to an independent topic, split them at the actual topic shift "
        "and supply a summary for each closed preceding stretch; an isolated unrelated single SB "
        "may be omitted, but do not omit all o's.\n"
        "4. closed: true, with a summary, when the talk has left the stretch. Only the one "
        "stretch the talk is still on at the end may be false, with no summary: it is summarized "
        "when it closes.\n"
        "\n"
        "## Writing the summary\n"
        "5. summary, only for a closed stretch (one with o's covers the o's too): one to three "
        "sentences, five things in this order: cause (what started it; none when the talk just "
        "began), who, when (the time range of its messages, as the SBs give it, not worked out "
        "further; no time given: leave it out), what they did, result. The result is what this "
        "stretch itself came to: what got done, what was settled, or where it was left; what the "
        "talk went on to afterwards is not written, that is the cause of the next stretch. A "
        "summary is one level above the SBs, of how this stretch went, not a retelling of each "
        "SB: do not list the items that came up, and write no values, parameters, versions, "
        "steps, code or lists. One kind of figure is written: one that is the result itself (the "
        "score rose 30%), the final result, not the start or the target.\n"
        "6. from: when a stretch takes up again what an earlier stretch in EARLIER was about, "
        "from names it (T2); its cause says in words which matter it carries on. No T, N, s or "
        "o number goes into a summary (its reader does not see them).\n"
        "7. settles: an SB above (o or s) in which the person says what became of something IN "
        "PROGRESS that had not happened yet: done, decided, called off, or changed (another date, "
        "another place, another way): "
        '{{"o2": ["N1"], "s5": ["N2"]}}. Only the same thing counts, not a similar topic; only '
        "the person's words count, not the assistant saying so, nor the person just asking again.\n"
        "\n"
        "Output only JSON:\n"
        '{{"stretches":[{{"sbs":"o1-o2,s1-s2","from":null,"closed":true,'
        '"summary":"Cause ..., who ..., when ..., what ..., result ..."}},'
        '{{"sbs":"s5-s7","from":"T2","closed":false,"summary":""}}],'
        '"settles":{{"s6":["N1"]}}}}\n'
        "\n"
        "EARLIER (earlier stretches):\n"
        "{earlier}\n"
        "\n"
        "IN PROGRESS (things still going on):\n"
        "{progress}\n"
        "\n"
        "{boundaries}"
        "SBS:\n"
        "{sbs}"
    ),
}


def stretch_prompt(
    lang: str, sbs: list[dict], open_sbs: list[dict], earlier: list[str], progress: list[str],
    *, breaks: list[bool] | None = None, session_starts: set[int] | None = None,
    flush_closed: bool = False,
) -> str:
    """sbs: {"text", "time"} of the window (s1 ...); open_sbs: the same of the stretch left open
    before (o1 ..., cut with the window's SBs as one sequence); earlier: summaries of earlier
    stretches (T1 ...); progress: steps still in progress (N1 ...)."""

    def lines(prefix: str, items: list[dict]) -> list[str]:
        return [
            f"{prefix}{n + 1} [{s['time']}] {s['text']}"
            if s.get("time")
            else f"{prefix}{n + 1} {s['text']}"
            for n, s in enumerate(items)
        ]

    notes = []
    if breaks and any(breaks):
        notes.append(
            "每个 TOPIC_BREAK 都会开启新话题，不能放进前面段的范围；独立单块可省略；"
            "插话后回到原题可接回。"
            if lang == "zh"
            else "Each TOPIC_BREAK starts a new topic. Never include a marked SB inside an "
            "earlier stretch's range; an isolated single-SB topic may be omitted, and a later "
            "return may rejoin the earlier stretch."
        )
    if session_starts:
        notes.append("SESSION_START 换会话，收口前段；段不能跨会话。"
                     if lang == "zh" else "SESSION_START ends the preceding session. "
                     "Close its stretches; no stretch may cross this boundary.")
    if flush_closed:
        notes.append("ARCHIVE_END 历史结束。各段全部收口并写摘要，独立单块可以省略。"
                     if lang == "zh" else "ARCHIVE_END closes every stretch. Supply its summary; "
                     "an independent singleton may be omitted.")
    new_lines = lines("s", sbs)
    for i, line in enumerate(new_lines):
        if i in (session_starts or ()) or (breaks and breaks[i]):
            tag = "SESSION_START" if i in (session_starts or ()) else "TOPIC_BREAK"
            label, _, body = line.partition(" ")
            new_lines[i] = f"{label} [{tag}] {body}"
    return STRETCH[lang].format(
        boundaries="".join(note + "\n" for note in notes),
        earlier="\n".join(f"T{n + 1}: {t}" for n, t in enumerate(earlier)) or "-",
        progress="\n".join(f"N{n + 1}: {t}" for n, t in enumerate(progress)) or "-",
        sbs="\n".join([*lines("o", open_sbs), *new_lines]),
    )


_SRANGE = re.compile(r"([os])(\d+)(?:\s*[-–~～至]\s*([os])?(\d+))?")


def parse_stretches(
    data: object, n_sbs: int, n_earlier: int, n_progress: int, n_open: int = 0, *,
    breaks: list[bool] | None = None, session_starts: set[int] | None = None,
    flush_closed: bool = False,
) -> dict:
    """{"stretches": [{"sbs": [i ...], "joins_open", "from": k | None, "closed", "summary"}],
    "open_summary": str, "settles": {i: [k ...]}} (0-based over the window's SBs). A stretch is
    the SBs on one course: they need not be next to each other, and an SB on no course is in no
    stretch (user 11-10: a remark on something else is not forced in, nor does it cut the course
    in two); an SB is in one stretch at most. The open stretch's o1..ok stay together: with s's
    in their stretch it is carried on (joins_open); alone, it has closed, and its summary is
    "open_summary". Only the stretch the talk is still on at the end stays open (of those said
    to be open, the one reaching furthest): every other one needs its summary, or it would never
    be summarized."""
    if not isinstance(data, dict) or not isinstance(data.get("stretches"), list):
        raise ValueError("'stretches' must be a list")
    total = n_open + n_sbs
    topic = {n_open + i for i, flag in enumerate(breaks or ()) if flag}
    sessions = {n_open + i for i in session_starts or ()}

    def at(prefix: str, n: str) -> int:
        k = int(n) - 1
        i = k if prefix == "o" else n_open + k
        if k < 0 or (prefix == "o" and k >= n_open) or i >= total:
            raise ValueError(f"{prefix}{n} is not one of the SBs given")
        return i

    def name(i: int) -> str:
        return f"o{i + 1}" if i < n_open else f"s{i - n_open + 1}"

    rows, taken = [], set()
    for x in data["stretches"]:
        if not isinstance(x, dict):
            raise ValueError("a stretch must be an object")
        idx: set[int] = set()
        for part in re.split(r"[,，、;；\s]+", str(x.get("sbs", "")).strip()):
            m = _SRANGE.fullmatch(part) if part else None
            if part and not m:
                raise ValueError(f"stretch sbs not SBs or ranges of them: {x.get('sbs')!r}")
            if m:
                lo = at(m.group(1), m.group(2))
                hi = at(m.group(3) or m.group(1), m.group(4) or m.group(2))
                if hi < lo:
                    raise ValueError(f"stretch sbs range backwards: {part}")
                idx.update(range(lo, hi + 1))
        if not idx:
            raise ValueError(f"a stretch without SBs: {x.get('sbs')!r}")
        if taken & idx:
            raise ValueError(f"{name(min(taken & idx))} is in two stretches")
        taken |= idx
        first, last = min(idx), max(idx)
        if any(first < boundary <= last for boundary in sessions):
            raise ValueError("a stretch crosses SESSION_START; close the previous session")
        bad = sorted((idx - {first}) & topic)
        if bad:
            offenders = ", ".join(name(i) for i in bad)
            raise ValueError(
                f"TOPIC_BREAK SB(s) {offenders} cannot belong to the stretch starting at "
                f"{name(first)}; start a new stretch there or omit an isolated SB"
            )
        if (flush_closed or last < max(sessions, default=-1)) and x.get("closed") is not True:
            if len(idx) == 1 and first >= n_open and not x.get("from"):
                continue  # this isolated SB needs no summary or open stretch
            if len(idx) == 1 and first < n_open and n_open > 1 and not x.get("from"):
                continue  # isolated single open SB omitted during split
            raise ValueError(f"close {name(first)}-{name(last)} and supply its summary")
        if len(idx) == 1 and first < n_open and n_open > 1 and not x.get("from"):
            continue  # isolated single open SB without from: treat as standalone
        rows.append((sorted(idx), x))
    if n_open:
        holders = [idx for idx, _ in rows if any(i < n_open for i in idx)]
        omitted_singleton = n_open == 1 and breaks and breaks[0] and not holders
        if not holders and not omitted_singleton:
            raise ValueError(
                f"include earlier open SB(s) o1-o{n_open}: close them with a summary or continue "
                "them into s1..."
            )
    said_open = [idx for idx, x in rows if not x.get("closed") and idx[-1] >= n_open]
    stays = max(said_open, key=lambda idx: idx[-1]) if said_open else None
    taken_open = {i for idx, _ in rows for i in idx if i < n_open}
    omitted_open = [i for i in range(n_open) if i not in taken_open]
    open_holders = [idx for idx, _ in rows if any(i < n_open for i in idx)]
    open_split = bool(
        n_open and (len(open_holders) > 1 or len(taken_open) < n_open)
    )
    out, open_summary, open_from = [], "", None
    for idx, x in sorted(rows, key=lambda r: r[0][-1]):
        frm = str(x.get("from") or "").strip()
        k = int(frm[1:]) - 1 if frm[:1] == "T" and frm[1:].isdigit() else None
        closed = idx is not stays
        summary = str(x.get("summary") or "").strip()[:2000]
        independent_open = idx == [0] and n_open == 1 and breaks and breaks[0]
        if idx[-1] < n_open and len(idx) >= 2 and x.get("closed") is not True:
            raise ValueError(f"close {name(idx[0])}-{name(idx[-1])} and supply its summary")
        if closed and not summary and not independent_open:
            raise ValueError(f"closed stretch {name(idx[0])}-{name(idx[-1])} has no summary")
        if idx[-1] < n_open and not open_split:  # the unsplit open stretch closed before s1
            open_summary = summary
            open_from = k if k is not None and 0 <= k < n_earlier else None
            continue
        open_idx = [i for i in idx if i < n_open]
        if idx[-1] < n_open and not open_summary:
            open_summary = summary
            open_from = k if k is not None and 0 <= k < n_earlier else None
        out.append(
            {
                "sbs": [i - n_open for i in idx if i >= n_open],
                "open_sbs": open_idx,
                "joins_open": bool(open_idx),
                "from": k if k is not None and 0 <= k < n_earlier else None,
                "closed": closed,
                "summary": summary if closed else "",
            }
        )
    settles: dict[int, list[int]] = {}
    open_settles: dict[int, list[int]] = {}
    for key, refs in (data.get("settles") or {}).items():
        k = str(key).strip()
        if not (k[:1] in ("s", "o") and k[1:].isdigit()):
            continue
        idx_1 = int(k[1:])
        got = [
            int(r[1:]) - 1
            for r in (refs if isinstance(refs, list) else [refs])
            if str(r)[:1] == "N" and str(r)[1:].isdigit() and 0 < int(str(r)[1:]) <= n_progress
        ]
        if not got:
            continue
        if k[0] == "s" and 0 < idx_1 <= n_sbs:
            settles[idx_1 - 1] = got
        elif k[0] == "o" and 0 < idx_1 <= n_open:
            open_settles[idx_1 - 1] = got
    return {
        "stretches": out,
        "open_summary": open_summary,
        "open_from": open_from,
        "omitted_open": omitted_open,
        "settles": settles,
        "open_settles": open_settles,
    }



def extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the output")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return json.loads(_escape_bare_quotes(text[start : end + 1]))
