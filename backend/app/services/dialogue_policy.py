from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Iterable, Literal, TypedDict


DialogueGapReason = Literal[
    "missing_customer_input",
    "missing_business_knowledge",
    "system_failure",
]


class AwaitingInput(TypedDict, total=False):
    kind: str
    fields: list[str]
    reason: DialogueGapReason
    prompt_key: str
    attempts: int


class DialogueState(TypedDict, total=False):
    version: int
    awaiting: AwaitingInput | None
    context: dict[str, Any]
    rental_period: dict[str, Any] | None
    pagination: dict[str, Any] | None
    last_tool: str | None
    thread_id: str | None


_LINK_ONLY_PATTERNS = (
    r"(?:只|仅|僅)(?:要|发|發|给|給)?.{0,40}(?:链接|連結|网址|網址|购买页|購買頁|购买页面|購買頁面)",
    r"(?:链接|連結|网址|網址)(?:就行|即可|便可)",
    r"(?:link|url)\s+only\b",
    r"(?:just|only)\s+(?:send|give|share).{0,12}\b(?:link|url)\b",
)
_NEXT_PAGE_PATTERNS = (
    r"^(?:下一页|下页|继续|更多|再来(?:一页)?|往后)$",
    r"^(?:next(?:page)?|more|continue)$",
    r"^(?:下一頁|下頁|繼續|更多|再來(?:一頁)?|往後)$",
)


def empty_dialogue_state() -> DialogueState:
    return {
        "version": 1,
        "awaiting": None,
        "context": {"entities": {}},
        "rental_period": None,
        "pagination": None,
        "last_tool": None,
        "thread_id": None,
    }


def normalize_dialogue_state(value: object) -> DialogueState:
    """Return a bounded, backward-compatible copy of persisted dialogue state."""

    state = empty_dialogue_state()
    if not isinstance(value, dict) or int(value.get("version", 1) or 1) != 1:
        return state
    raw = deepcopy(value)
    context = raw.get("context")
    if isinstance(context, dict):
        entities = context.get("entities")
        state["context"] = {
            "query": str(context.get("query") or "")[:1000] or None,
            "intent": str(context.get("intent") or "")[:40] or None,
            "entities": dict(entities) if isinstance(entities, dict) else {},
        }
    awaiting = raw.get("awaiting")
    if isinstance(awaiting, dict):
        fields = [str(item)[:50] for item in awaiting.get("fields", []) if str(item)]
        state["awaiting"] = {
            "kind": str(awaiting.get("kind") or "detail")[:50],
            "fields": fields[:3],
            "reason": (
                awaiting.get("reason")
                if awaiting.get("reason")
                in {
                    "missing_customer_input",
                    "missing_business_knowledge",
                    "system_failure",
                }
                else "missing_customer_input"
            ),
            "prompt_key": str(awaiting.get("prompt_key") or "")[:80],
            "attempts": max(1, min(int(awaiting.get("attempts", 1) or 1), 2)),
        }
    rental_period = raw.get("rental_period")
    if isinstance(rental_period, dict):
        state["rental_period"] = dict(rental_period)
    pagination = raw.get("pagination")
    if isinstance(pagination, dict):
        state["pagination"] = {
            "kind": str(pagination.get("kind") or "")[:40],
            "cursor": str(pagination.get("cursor") or "")[:200] or None,
            "offset": max(0, int(pagination.get("offset", 0) or 0)),
            "page_size": max(1, min(int(pagination.get("page_size", 10) or 10), 10)),
            "has_more": bool(pagination.get("has_more")),
            "total": max(0, int(pagination.get("total", 0) or 0)),
        }
    state["last_tool"] = str(raw.get("last_tool") or "")[:80] or None
    state["thread_id"] = str(raw.get("thread_id") or "")[:120] or None
    return state


def set_context(
    state: DialogueState,
    *,
    query: str | None = None,
    intent: str | None = None,
    entities: dict[str, Any] | None = None,
) -> DialogueState:
    updated = normalize_dialogue_state(state)
    current = dict(updated.get("context") or {})
    if query is not None:
        current["query"] = query.strip()[:1000] or None
    if intent is not None:
        current["intent"] = intent[:40]
    if entities:
        known = dict(current.get("entities") or {})
        known.update({key: value for key, value in entities.items() if value is not None})
        current["entities"] = known
    updated["context"] = current
    return updated


def set_awaiting(
    state: DialogueState,
    *,
    kind: str,
    fields: Iterable[str],
    prompt_key: str,
    reason: DialogueGapReason = "missing_customer_input",
) -> DialogueState:
    """Set one pending question and stop repeating it after two no-progress turns."""

    updated = normalize_dialogue_state(state)
    selected = [str(item)[:50] for item in fields if str(item)][:2]
    previous = updated.get("awaiting")
    same_question = bool(
        previous
        and previous.get("kind") == kind
        and list(previous.get("fields") or []) == selected
    )
    attempts = min(2, int(previous.get("attempts", 1)) + 1) if same_question else 1
    updated["awaiting"] = {
        "kind": kind[:50],
        "fields": selected,
        "reason": reason,
        "prompt_key": prompt_key[:80],
        "attempts": attempts,
    }
    return updated


def clear_awaiting(state: DialogueState) -> DialogueState:
    updated = normalize_dialogue_state(state)
    updated["awaiting"] = None
    return updated


def awaiting_input_compatibility(state: DialogueState) -> str | None:
    awaiting = state.get("awaiting")
    if not awaiting:
        return None
    return str(awaiting.get("kind") or "") or None


def exhausted_question(state: DialogueState) -> bool:
    awaiting = state.get("awaiting")
    return bool(awaiting and int(awaiting.get("attempts", 0) or 0) >= 2)


def is_link_only_request(message: str) -> bool:
    normalized = re.sub(r"\s+", " ", message.strip()).casefold()
    return any(re.search(pattern, normalized, re.I) for pattern in _LINK_ONLY_PATTERNS)


def is_next_page_request(message: str) -> bool:
    normalized = re.sub(r"[\s，。！？,.!?]+", "", message.strip()).casefold()
    return any(re.fullmatch(pattern, normalized, re.I) for pattern in _NEXT_PAGE_PATTERNS)


def requests_purchase_link(message: str) -> bool:
    return bool(
        re.search(
            r"(?:购买|購買|下单|下單|商品|產品)?(?:链接|連結|网址|網址)"
            r"|\b(?:purchase\s+)?(?:link|url)\b",
            message,
            re.I,
        )
    )


def is_bare_link_followup(message: str) -> bool:
    if not requests_purchase_link(message):
        return False
    residue = re.sub(
        r"(?:购买|購買|下单|下單|商品|產品|链接|連結|网址|網址|link|url|"
        r"只|仅|僅|要|给|給|发|發|我|的|请|請|把|就行|即可)",
        "",
        message.casefold(),
        flags=re.I,
    )
    return not re.sub(r"[^a-z0-9\u3400-\u9fff]+", "", residue)


def selected_option_index(message: str) -> int | None:
    """Return a zero-based option selection only for an explicit short choice."""

    normalized = re.sub(r"\s+", "", message.strip()).casefold()
    words = {
        "一": 0,
        "二": 1,
        "两": 1,
        "兩": 1,
        "三": 2,
        "first": 0,
        "second": 1,
        "third": 2,
    }
    chinese = re.search(r"第?([一二两兩三123])(?:个|個|款|项|項|種|种)?", normalized)
    if chinese and (
        chinese.group(0).startswith("第")
        or re.search(r"(?:个|個|款|项|項|種|种)", chinese.group(0))
        or re.fullmatch(r"[123]", normalized)
    ):
        # A classifier must not turn ordinary quantity phrases such as
        # “一个人去韩国” into “choose option 1”.  A non-ordinal Chinese choice
        # is accepted only when the remaining text is short choice/link
        # boilerplate.
        if not chinese.group(0).startswith("第") and not re.fullmatch(
            r"[123]", normalized
        ):
            residue = normalized[: chinese.start()] + normalized[chinese.end() :]
            residue = re.sub(
                r"(?:给我|給我|给|給|要|链接|連結|网址|網址|购买|購買|选|選|选择|選擇|option|link|url)",
                "",
                residue,
                flags=re.I,
            )
            if re.sub(r"[^a-z0-9\u3400-\u9fff]+", "", residue):
                return None
        token = chinese.group(1)
        return int(token) - 1 if token.isdigit() else words[token]
    english = re.search(r"\b(first|second|third)(?:\s+(?:one|option))?\b", message, re.I)
    if english:
        return words[english.group(1).casefold()]
    option = re.search(r"\boption\s*([123])\b", message, re.I)
    return int(option.group(1)) - 1 if option else None


def has_high_usage_preference(message: str) -> bool:
    normalized = message.casefold()
    return any(
        term in normalized
        for term in (
            "高用量",
            "大流量",
            "很多流量",
            "无限",
            "無限",
            "不限量",
            "unlimited",
            "high data",
            "heavy use",
        )
    )


def missing_customer_question(message: str) -> tuple[str, list[str], str] | None:
    """Choose the one customer-provided detail that unlocks the next answer."""

    normalized = re.sub(r"\s+", " ", message.strip()).casefold()
    if not normalized:
        return "support_subject", ["support_subject"], "knowledge_detail"
    compatibility = any(
        term in normalized
        for term in ("兼容", "支持 esim", "支援 esim", "能用 esim", "可用 esim", "compatible")
    )
    has_model = bool(
        re.search(
            r"\b(?:iphone|pixel|galaxy|huawei|xiaomi|redmi|oppo|vivo|oneplus|"
            r"samsung|honor|mate|find|reno)\s*[a-z0-9+\- ]{0,18}\d\b",
            normalized,
            re.I,
        )
    )
    if compatibility and not has_model:
        return "device_model", ["device_model"], "compatibility_detail"
    installation = any(
        term in normalized
        for term in ("安装", "安裝", "激活", "啟用", "启用", "setup", "install", "activate")
    )
    has_os = any(term in normalized for term in ("iphone", "ios", "android", "安卓"))
    if installation and "esim" in normalized and not has_os:
        return "device_os", ["device_os"], "setup_detail"
    generic_trouble = any(
        term in normalized
        for term in ("不能用", "用不了", "無法使用", "无法使用", "not working", "doesn't work")
    )
    explicit_symptom = any(
        term in normalized
        for term in (
            "连不上",
            "連不上",
            "无网络",
            "無網絡",
            "没网",
            "冇網",
            "网速慢",
            "網速慢",
            "掉线",
            "斷線",
            "no internet",
            "cannot connect",
            "slow",
        )
    )
    if generic_trouble and not explicit_symptom:
        return "troubleshooting_symptom", ["symptom"], "troubleshooting_detail"
    vague = bool(
        re.fullmatch(
            r"(?:这个|這個|那个|那個|产品|產品|wifi|esim|请问|請問|咨询|諮詢|"
            r"help|question|this|that|product|\s|[?？!.。])+",
            normalized,
            re.I,
        )
    )
    if vague:
        return "support_subject", ["support_subject"], "knowledge_detail"
    return None


def role_history(history: Iterable[object]) -> list[tuple[str, str]]:
    """Normalize legacy strings and new role dictionaries without elevating user text."""

    result: list[tuple[str, str]] = []
    for item in history:
        if isinstance(item, dict):
            raw_role = str(item.get("role") or "user").casefold()
            content = str(item.get("content") or "").strip()
        else:
            raw_role, separator, body = str(item).partition(":")
            if separator and raw_role.strip().casefold() in {
                "customer",
                "user",
                "assistant",
                "agent",
                "ai",
            }:
                content = body.strip()
            else:
                raw_role = "user"
                content = str(item).strip()
        if not content:
            continue
        role = "user" if raw_role.strip().casefold() in {"customer", "user"} else "assistant"
        result.append((role, content[:4000]))
    return result


__all__ = [
    "AwaitingInput",
    "DialogueGapReason",
    "DialogueState",
    "awaiting_input_compatibility",
    "clear_awaiting",
    "empty_dialogue_state",
    "exhausted_question",
    "is_link_only_request",
    "is_bare_link_followup",
    "is_next_page_request",
    "requests_purchase_link",
    "selected_option_index",
    "has_high_usage_preference",
    "missing_customer_question",
    "normalize_dialogue_state",
    "role_history",
    "set_awaiting",
    "set_context",
]
