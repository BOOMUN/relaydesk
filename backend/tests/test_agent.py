from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langgraph.prebuilt import ToolNode

from backend.app.services.agent import (
    AI_REPLY_LABEL,
    AI_REPLY_FOOTER,
    AI_REPLY_FOOTER_CN,
    AI_REPLY_SEPARATOR,
    ORDER_WRITE_HANDOFF_REASON,
    VIP_PLAN_ANSWER_EN,
    VIP_PLAN_ANSWER_ZH,
    VIP_PLAN_SOURCE,
    _detect_language,
    _fallback_english_retrieval_query,
    _fallback_classify,
    _is_vip_query,
    _is_troubleshooting_query,
    _deterministic_knowledge_reply,
    _deterministic_evidence_supports_query,
    _normalize_answer_script,
    _reply_language,
    _selected_price_reply,
    _structured_business_values_are_grounded,
    answer_has_language_mismatch,
    answer_implies_handoff,
    format_ai_customer_message,
    QueryRewrite,
    SupportAgentWorkflow,
    support_agent_workflow,
)


def test_structured_money_requires_exact_amount_from_the_cited_product() -> None:
    context = [
        {
            "evidence_id": "E1",
            "source_type": "structured_product",
            "title": "Product A",
            "content": "Product A: HK$480",
            "source_url": "https://shop.example.com/a",
        },
        {
            "evidence_id": "E2",
            "source_type": "structured_product",
            "title": "Product B",
            "content": "Product B: HK$48",
            "source_url": "https://shop.example.com/b",
        },
    ]

    assert _structured_business_values_are_grounded("Product A: HKD 480 [E1]", context)
    assert not _structured_business_values_are_grounded("Product A: HK$48 [E1]", context)
    assert not _structured_business_values_are_grounded("Product A: HK$48", context)
    assert not _structured_business_values_are_grounded(
        "Product A: HK$48 [E2]; Product B: HK$480 [E1]",
        context,
    )


def test_cached_stale_price_is_labeled_as_reference_and_does_not_promise_stock() -> None:
    option = {
        "name": "Japan WiFi",
        "currency": "HKD",
        "price_amount": "40.00",
        "unit": "day",
        "url": "https://shop.example.com/japan",
        "last_seen_at": (datetime.now(timezone.utc) - timedelta(days=3)).isoformat(),
        "freshness_status": "fresh",
    }

    answer = _selected_price_reply(option, "en")

    assert "Reference price" in answer
    assert "last synced" in answer
    assert "current price and availability" in answer
    assert "in stock" not in answer.casefold()


def test_detects_simplified_and_traditional_chinese() -> None:
    assert _detect_language("请问一家四口去日本，如何选择 WiFi 蛋？") == "zh-CN"
    assert _detect_language("請問一家四口去日本，如何選擇 WiFi 蛋？") == "zh-TW"


def test_detects_english_without_cjk_text() -> None:
    assert _detect_language("Which option is better for a family?") == "en"


def test_normalizes_answer_character_set() -> None:
    assert _normalize_answer_script("旅行時間與日數", "zh-CN") == "旅行时间与日数"
    assert _normalize_answer_script("旅行时间与日数", "zh-TW") == "旅行時間與日數"
    assert _normalize_answer_script("Travel time", "en") == "Travel time"


def test_customer_ai_message_uses_the_customer_visible_template() -> None:
    expected_simplified = (
        f"{AI_REPLY_LABEL}\n旅行时间\n"
        f"{AI_REPLY_SEPARATOR}\n{AI_REPLY_FOOTER_CN}"
    )
    expected_traditional = (
        f"{AI_REPLY_LABEL}\n旅行時間\n"
        f"{AI_REPLY_SEPARATOR}\n{AI_REPLY_FOOTER}"
    )
    assert format_ai_customer_message("旅行时间", language="zh-CN") == expected_simplified
    assert format_ai_customer_message("AI回答\n已標記", language="zh-TW") == (
        f"{AI_REPLY_LABEL}\n已標記\n{AI_REPLY_SEPARATOR}\n{AI_REPLY_FOOTER}"
    )
    assert (
        format_ai_customer_message(expected_traditional, language="zh-TW")
        == expected_traditional
    )
    assert format_ai_customer_message("Travel time", language="en") == "AI response\nTravel time"


def test_reply_language_tracks_english_and_respects_language_switches() -> None:
    assert _reply_language("How much is Japan WiFi?") == "en"
    assert _reply_language("5", preferred_language="en") == "en"
    assert _reply_language("日本 WiFi 多少錢？", preferred_language="en") == "zh-TW"
    assert _reply_language("日本 WiFi 多少钱？") == "zh-CN"


def test_reply_language_guard_allows_technical_tokens_but_rejects_mixed_prose() -> None:
    assert answer_has_language_mismatch("日本 WiFi 蛋支援 eSIM 與 FUP 說明。", "zh-TW") is False
    assert answer_has_language_mismatch("日本 WiFi is available and ready for pickup.", "zh-TW") is True
    assert answer_has_language_mismatch("Japan WiFi supports eSIM and FUP.", "en") is False
    assert answer_has_language_mismatch("Japan WiFi 可於機場領取。", "en") is True


def test_guard_turns_handoff_wording_into_real_handoff_state() -> None:
    guarded = support_agent_workflow._guard(
        {
            "reply_parts": ["If it is not listed, a human agent will continue to assist you."],
            "language": "en",
            "handoff": False,
        }
    )
    assert answer_implies_handoff(guarded["answer"]) is True
    assert guarded["handoff"] is True
    assert answer_implies_handoff("A human agent will confirm the counter for you.") is True


@pytest.mark.parametrize(
    "answer",
    (
        "目前資料未提及租借日本 WiFi 蛋是否有贈禮，會由專人為你跟進確認。",
        "資料不足，會由客服專員跟進確認。",
    ),
)
def test_guard_detects_chinese_human_follow_up_promises(answer: str) -> None:
    guarded = support_agent_workflow._guard(
        {"reply_parts": [answer], "language": "zh-TW", "handoff": False}
    )
    assert guarded["handoff"] is True
    assert answer_implies_handoff(guarded["answer"]) is True


def test_guard_keeps_verified_catalog_context_ai_owned() -> None:
    guarded = support_agent_workflow._guard(
        {
            "reply_parts": ["資料不足，會由客服專員跟進確認。"],
            "language": "zh-TW",
            "handoff": False,
            "context": [
                {
                    "source_type": "structured_product",
                    "title": "泰國 eSIM",
                    "content": "產品：泰國 eSIM\n價格方案：HK$35",
                }
            ],
        }
    )
    assert guarded["handoff"] is False
    assert "泰國 eSIM" in guarded["answer"]


def test_knowledge_navigation_text_does_not_imply_a_real_handoff() -> None:
    assert answer_implies_handoff("請確認客服回覆時間及聯絡方法。") is False


def test_troubleshooting_query_is_kept_out_of_product_catalog_routing() -> None:
    assert _is_troubleshooting_query("The battery drains very quickly.") is True
    assert _is_troubleshooting_query("手机显示 SIM 卡无效") is True
    assert _is_troubleshooting_query("我想买 Type-C 数据线") is False


def test_verified_airport_evidence_has_an_english_deterministic_reply() -> None:
    parts = _deterministic_knowledge_reply(
        "Where do I pick up the device at Hong Kong airport?",
        [
            {
                "title": "Hong Kong airport pickup guide",
                "content": (
                    "香港機場可安排 WiFi 蛋取機。出發前應確認櫃檯位置、"
                    "營業時間、預訂編號或身份證明，以及還機方式。"
                ),
                "source_type": "knowledge",
            }
        ],
        "en",
    )
    assert len(parts) == 1
    assert "Hong Kong airport" in parts[0]
    assert "human agent" not in parts[0].casefold()


def test_english_esim_install_fallback_asks_only_for_phone_os() -> None:
    parts = _deterministic_knowledge_reply(
        "How do I install and activate an eSIM?",
        [
            {
                "title": "eSIM installation guide",
                "content": "Confirm eSIM support, then scan the QR code to install and activate the eSIM.",
                "source_type": "knowledge",
            }
        ],
        "en",
    )
    assert len(parts) == 1
    assert "iPhone" in parts[0]
    assert "Android" in parts[0]
    assert "no-service" not in parts[0]
    assert "destination" not in parts[0]


def test_guard_fails_closed_when_mixed_language_cannot_be_rewritten() -> None:
    guarded = support_agent_workflow._guard(
        {
            "reply_parts": ["Japan WiFi 可以在机场领取。"],
            "language": "en",
            "handoff": False,
        }
    )
    assert guarded["handoff"] is True
    assert guarded["sources"] == []
    assert answer_has_language_mismatch(guarded["answer"], "en") is False


def test_evidence_validator_rejects_shared_product_words_without_feature_support() -> None:
    document = Document(
        page_content="WiFi 蛋租借、機場取還及多人共享說明。",
        metadata={
            "title": "WiFi 蛋常見問題",
            "source": "https://help.example.com/wifi-faq",
        },
    )
    assert _deterministic_evidence_supports_query(
        "WiFi 蛋支持量子衛星加密協議嗎？",
        document,
    ) is False
    returns = Document(
        page_content="客戶簽收商品後七天內可以申請退貨。",
        metadata={"title": "退換貨政策", "source": "https://help.example.com/returns"},
    )
    assert _deterministic_evidence_supports_query("商品退貨期限是多久？", returns) is True


def test_deterministic_fallback_does_not_use_generic_wifi_page_for_unknown_fact() -> None:
    parts = _deterministic_knowledge_reply(
        "你们的 WiFi 蛋是否支持在月球使用？",
        [
            {
                "title": "WiFi 蛋租借价格攻略",
                "content": "比较 WiFi 蛋价格时，应同时查看每日租金和多人共享说明。",
                "source": "https://help.example.com/wifi-prices",
                "source_type": "knowledge",
            }
        ],
        "zh-CN",
    )
    assert parts == []


def test_structured_fallback_is_customer_facing_and_limits_recommendations() -> None:
    parts = support_agent_workflow._structured_context_reply_parts(
        {
            "context": [
                {
                    "title": "日本 eSIM",
                    "source_type": "structured_product",
                    "content": (
                        "结构化产品目录（优先资料）\n产品：日本 eSIM\n类型：eSIM 套餐\n"
                        "供应状态：产品存在，目前可供应\n价格方案：\n"
                        "• 3GB / 5日｜HK$48\n  购买链接：https://shop.example/1\n"
                        "• 5GB / 7日｜HK$68\n  购买链接：https://shop.example/2\n"
                        "• 10GB / 15日｜HK$128\n  购买链接：https://shop.example/3\n"
                        "• 无限 / 10日｜HK$198\n  购买链接：https://shop.example/4"
                    ),
                }
            ]
        },
        "zh-CN",
    )
    answer = "\n\n".join(parts)
    assert "结构化产品目录" not in answer
    assert "优先资料" not in answer
    assert "目前可供应" not in answer
    assert answer.count("•") == 3
    assert "https://shop.example/4" not in answer


def test_language_guard_allows_catalog_carrier_and_network_tokens() -> None:
    answer = "產品說明：曼谷、布吉、清邁全境覆蓋 AIS / dtac 4G/5G 網絡。"
    assert answer_has_language_mismatch(answer, "zh-TW") is False


def test_retrieve_uses_one_bounded_langgraph_query_rewrite_retry(monkeypatch) -> None:
    class FakeRewriteModel:
        def with_structured_output(self, schema, method=None):
            assert schema is QueryRewrite
            return RunnableLambda(lambda _: QueryRewrite(query="泰國 eSIM 產品價格"))

    monkeypatch.setattr(support_agent_workflow, "model", FakeRewriteModel())
    assert support_agent_workflow._route_after_retrieve(
        {"context": [], "query_rewrite_count": 0}
    ) == "rewrite_query"
    assert support_agent_workflow._route_after_retrieve(
        {"context": [], "query_rewrite_count": 1}
    ) == "generate"
    assert support_agent_workflow._route_after_retrieve(
        {"context": [{"source_type": "knowledge"}], "query_rewrite_count": 0}
    ) == "generate"

    rewritten = support_agent_workflow._rewrite_query(
        {
            "message": "這個多少錢",
            "effective_message": "這個多少錢",
            "history": ["customer: 泰國 eSIM"],
            "query_rewrite_count": 0,
            "product_intent": False,
        }
    )
    assert rewritten["effective_message"] == "泰國 eSIM 產品價格"
    assert rewritten["rewritten_query"] == "泰國 eSIM 產品價格"
    assert rewritten["query_rewrite_count"] == 1


def test_retrieve_does_not_retry_after_rewrite_when_model_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(support_agent_workflow, "model", None)
    assert support_agent_workflow._route_after_retrieve(
        {"context": [], "query_rewrite_count": 0}
    ) == "generate"


def test_artificial_intelligence_is_not_a_handoff_request() -> None:
    """人工智能 contains 人工 but must never trigger the human-agent shortcut."""

    from backend.app.services.agent import _is_explicit_handoff_request

    assert _is_explicit_handoff_request("帮我写一篇关于人工智能的作文") is False
    assert _is_explicit_handoff_request("人工智能会取代客服吗") is False
    assert _is_explicit_handoff_request("转人工") is True
    assert _is_explicit_handoff_request("我要人工") is True
    assert _is_explicit_handoff_request("人工") is True


def test_product_typo_detection_candidates() -> None:
    """essim should resolve to eSIM so the clarify node can confirm it."""

    from backend.app.services.agent import _canonical_product_typo

    assert _canonical_product_typo("essim") == "eSIM"
    assert _canonical_product_typo("esim") is None
    assert _canonical_product_typo("wifi") is None
    assert _canonical_product_typo("帮我写作文") is None


def test_bare_price_followup_reuses_stored_pricing_context(
    authenticated_client,
) -> None:
    """要多少钱 after a quote must reuse destination/product/days context."""

    from fastapi.testclient import TestClient  # noqa: F401

    from backend.app.database import SessionLocal
    from backend.app.services.agent import support_agent_workflow
    from backend.app.services.product_price_ingestion import persist_product_catalog
    from backend.tests.test_product_prices import create_source, sample_product

    del authenticated_client
    source_id = create_source()
    with SessionLocal() as db:
        source = db.get(
            __import__(
                "backend.app.models", fromlist=["ProductPriceSource"]
            ).ProductPriceSource,
            source_id,
        )
        persist_product_catalog(
            db,
            source,
            [
                sample_product(
                    "jp-esim-context",
                    "日本 eSIM",
                    "68",
                    category="esim",
                    product_type="esim",
                )
            ],
        )
        db.commit()

    state = {
        "version": 1,
        "awaiting": None,
        "context": {
            "query": "我下个月想去日本，两个人 esim 7-8天",
            "intent": "pricing",
            "entities": {"product_type": "esim", "destination": "日本"},
        },
        "rental_period": {
            "days": 8,
            "start_date": None,
            "end_date": None,
            "source": "duration",
        },
        "pagination": None,
        "last_tool": "query_product_prices",
        "thread_id": None,
    }
    with SessionLocal() as db:
        result = support_agent_workflow.run(
            db,
            tenant_id=1,
            conversation_id=-990001,
            customer_name="bare price test",
            customer_phone="",
            message="要多少钱",
            history=[],
            previous_dialogue_state=state,
        )
    assert result.route == "pricing"
    assert result.handoff is False
    assert "日本 eSIM" in result.answer


def test_graph_uses_prebuilt_tool_node_and_hides_injected_runtime() -> None:
    graph = support_agent_workflow.graph.get_graph()
    assert set(graph.nodes) == {
        "__start__",
        "agent",
        "tools",
        "clarify",
        "guard",
        "__end__",
    }
    assert isinstance(graph.nodes["tools"].data, ToolNode)
    schemas = {
        item.name: set(item.tool_call_schema.model_json_schema()["properties"])
        for item in support_agent_workflow.tools
    }
    assert schemas == {
        "search_support_knowledge": {"query"},
        "query_product_prices": {"query"},
        "lookup_customer_order": {"order_reference"},
        "get_vip_plan": set(),
        "ask_customer": {"question"},
        "transfer_to_human": {"reason"},
    }


def test_unconnected_order_tool_is_executed_and_hands_off_without_fake_status() -> None:
    class FakeToolCallingModel:
        def bind_tools(self, tools, **kwargs):
            assert "lookup_customer_order" in {item.name for item in tools}
            assert kwargs["parallel_tool_calls"] is False
            return self

        @staticmethod
        def invoke(_messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_customer_order",
                        "args": {"order_reference": "ORD-1001"},
                        "id": "test-order-tool-call",
                    }
                ],
            )

    from backend.app.database import SessionLocal

    workflow = SupportAgentWorkflow()
    workflow.model = FakeToolCallingModel()
    with SessionLocal() as db:
        result = workflow.run(
            db,
            tenant_id=1,
            conversation_id=981900,
            customer_name="ToolNode test",
            customer_phone="+85260000000",
            message="tracking ORD-1001",
            history=[],
        )

    assert result.route == "handoff"
    assert result.handoff is True
    assert "not connected" in result.answer
    assert "shipped" not in result.answer
    assert result.reason == "order_service_unavailable"


def test_tool_router_keeps_history_in_real_roles() -> None:
    captured: list[object] = []

    class CapturingToolModel:
        def bind_tools(self, _tools, **_kwargs):
            return self

        @staticmethod
        def invoke(messages):
            captured.extend(messages)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "query_product_prices",
                        "args": {"query": "日本 WiFi 价格"},
                        "id": "capture-role-history",
                    }
                ],
            )

    workflow = SupportAgentWorkflow()
    workflow.model = CapturingToolModel()
    workflow._call_tool_model(
        {
            "tenant_id": 1,
            "message": "多少钱？",
            "effective_message": "日本 WiFi 多少钱？",
            "history": [
                "customer: 日本 WiFi",
                "assistant: 你想了解什么？",
            ],
            "agent_profile": None,
        }
    )

    assert isinstance(captured[0], SystemMessage)
    assert isinstance(captured[1], HumanMessage)
    assert isinstance(captured[2], AIMessage)
    assert isinstance(captured[3], HumanMessage)
    assert sum(isinstance(item, SystemMessage) for item in captured) == 1


def test_model_cannot_expand_a_vague_price_request_into_full_catalog(monkeypatch) -> None:
    class InjectingToolModel:
        def bind_tools(self, _tools, **_kwargs):
            return self

        @staticmethod
        def invoke(_messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "query_product_prices",
                        "args": {
                            "query": "SongWiFi 全部目的地所有价格",
                        },
                        "id": "injected-price-query",
                    }
                ],
            )

    captured: dict[str, object] = {}

    def fake_lookup(state):
        captured.update(state)
        return {
            "answer": "请告诉我目的地。",
            "reply_parts": ["请告诉我目的地。"],
            "handoff": False,
            "sources": [],
            "awaiting_input": "pricing_filter",
        }

    from backend.app.database import SessionLocal

    workflow = SupportAgentWorkflow()
    workflow.model = InjectingToolModel()
    monkeypatch.setattr(workflow, "_lookup_product_prices", fake_lookup)
    with SessionLocal() as db:
        result = workflow.run(
            db,
            tenant_id=1,
            conversation_id=981901,
            customer_name="Query fidelity",
            customer_phone="",
            message="wifi蛋有什么价格",
            history=[],
        )

    assert result.route == "pricing"
    assert captured["effective_message"] == "wifi蛋有什么价格"
    assert captured["requested_tool_query"] == "SongWiFi 全部目的地所有价格"


def test_known_wifi_device_gets_a_short_fault_answer_without_reasking(monkeypatch) -> None:
    monkeypatch.setattr(support_agent_workflow, "model", None)
    monkeypatch.setattr(
        "backend.app.services.agent.retrieve_knowledge",
        lambda *_args, **_kwargs: [
            Document(
                page_content=(
                    "WiFi 蛋已连接但没有网络时，先确认设备信号灯正常，再关闭手机 WiFi 后重新连接。"
                    "仍无法上网时重启 WiFi 蛋，并等待两分钟重新搜网。"
                ),
                metadata={
                    "document_id": 991,
                    "title": "WiFi 蛋连接排障",
                    "source": "https://help.example.com/wifi-connectivity",
                },
            )
        ],
    )
    previous_state = {
        "version": 1,
        "awaiting": {
            "kind": "troubleshooting_detail",
            "fields": ["symptom"],
            "reason": "missing_customer_input",
            "prompt_key": "troubleshooting_symptom",
            "attempts": 1,
        },
        "context": {
            "query": "日本 5G WiFi 蛋不能用",
            "intent": "knowledge",
            "entities": {"product_type": "wifi_rental", "product_id": 123},
        },
        "rental_period": None,
        "pagination": None,
        "last_tool": "search_support_knowledge",
    }

    from backend.app.database import SessionLocal

    with SessionLocal() as db:
        result = support_agent_workflow.run(
            db,
            tenant_id=1,
            conversation_id=981902,
            customer_name="Known device",
            customer_phone="",
            message="已经连上，但没有网络",
            history=[],
            continuation_intent="knowledge",
            context_query="日本 5G WiFi 蛋不能用",
            previous_dialogue_state=previous_state,
        )

    assert result.route == "knowledge"
    assert result.handoff is False
    assert result.awaiting_input is None
    assert result.dialogue_state["awaiting"] is None
    assert len(result.answer) < 900
    assert "设备型号" not in result.answer


def test_english_knowledge_query_gets_deterministic_chinese_search_terms() -> None:
    assert _fallback_english_retrieval_query("How do I install an eSIM?") == "eSIM 安装 设置"
    airport = _fallback_english_retrieval_query(
        "Where can I pick up the WiFi device at the airport?"
    )
    assert "WiFi 上网设备" in airport
    assert "取机 领取" in airport
    assert "机场 柜台" in airport
    assert "WiFi" in airport
    assert "营业时间 服务时间" in _fallback_english_retrieval_query(
        "What are your business hours?"
    )
    comparison = _fallback_english_retrieval_query(
        "For a multi-country Europe trip, should I use one WiFi device or several SIM cards?"
    )
    assert "欧洲" in comparison
    assert "多国旅行" in comparison
    assert "选择 比较" in comparison
    assert "SIM 卡 电话卡" in comparison


@pytest.mark.parametrize(
    "message, intent",
    (
        ("Hi", "greeting"),
        ("How much is Japan 5G WiFi?", "pricing"),
        ("How much?", "pricing"),
        ("How do I install an eSIM?", "knowledge"),
        ("Where can I pick up the WiFi device at the airport?", "knowledge"),
    ),
)
def test_english_fallback_routes_common_support_questions(message: str, intent: str) -> None:
    decision = _fallback_classify(message)
    assert decision.intent == intent
    assert decision.language == "en"


@pytest.mark.parametrize(
    "message",
    (
        "取消订单 ORD-1001",
        "請幫我取消訂單 ORD-1001",
        "修改订单地址 ORD-1001",
        "我要更改收貨地址",
        "订单里删除一件商品",
        "cancel order ORD-1001",
        "change the delivery address for order ORD-1001",
    ),
)
def test_order_write_actions_are_deterministic_handoffs(message: str) -> None:
    decision = _fallback_classify(message)
    assert decision.intent == "handoff"
    assert decision.reason == ORDER_WRITE_HANDOFF_REASON


@pytest.mark.parametrize(
    "message",
    (
        "查询订单 ORD-1001",
        "物流怎么查",
        "tracking ORD-9999",
    ),
)
def test_read_only_order_queries_still_use_order_tool(message: str) -> None:
    assert _fallback_classify(message).intent == "order"


@pytest.mark.parametrize(
    "message",
    (
        "怎么样才能成为VIP",
        "如何升级会员",
        "VIP优惠怎么用",
        "租三次有什么奖励",
        "常客有优惠吗",
        "我租了三次能升级吗",
        "How can I become a VIP?",
        "What are the VIP benefits?",
        "Do repeat renters get a discount?",
        "Are there perks for frequent customers?",
        "What are the loyalty rewards?",
        "I rented three times; am I eligible?",
    ),
)
def test_vip_aliases_are_recognized_as_verified_knowledge(message: str) -> None:
    decision = _fallback_classify(message)
    assert decision.intent == "knowledge"
    assert _is_vip_query(message) is True


def test_viper_is_not_a_vip_alias() -> None:
    assert _is_vip_query("viper camera") is False


def test_vip_question_uses_fixed_official_answer_without_handoff() -> None:
    from backend.app.database import SessionLocal

    with SessionLocal() as db:
        result = support_agent_workflow.run(
            db,
            tenant_id=1,
            conversation_id=981001,
            customer_name="VIP test",
            customer_phone="",
            message="怎么样才能成为VIP",
            history=[],
        )

    assert result.route == "knowledge"
    assert result.handoff is False
    assert result.answer == _normalize_answer_script(VIP_PLAN_ANSWER_ZH, "zh-CN")
    assert "累计租满3次" in result.answer
    assert "额外9折" in result.answer
    assert "免费外游小礼物" in result.answer
    assert "送完即止" in result.answer
    assert "WhatsApp" in result.answer
    assert result.sources[0]["source"] == VIP_PLAN_SOURCE
    assert result.sources[0]["deterministic"] is True


@pytest.mark.parametrize(
    "message",
    (
        "租三次有什么奖励",
        "常客有优惠吗",
        "我租了三次能升级吗",
        "Do repeat renters get a discount?",
        "Are there perks for frequent customers?",
        "What are the loyalty rewards?",
        "I rented three times; am I eligible?",
    ),
)
def test_implicit_vip_paraphrases_use_the_same_fixed_answer(message: str) -> None:
    from backend.app.database import SessionLocal

    with SessionLocal() as db:
        result = support_agent_workflow.run(
            db,
            tenant_id=1,
            conversation_id=981100 + abs(hash(message)) % 1000,
            customer_name="VIP paraphrase test",
            customer_phone="",
            message=message,
            history=[],
        )

    language = _detect_language(message)
    expected = VIP_PLAN_ANSWER_EN if language == "en" else _normalize_answer_script(
        VIP_PLAN_ANSWER_ZH,
        language,
    )
    assert result.route == "knowledge"
    assert result.handoff is False
    assert result.answer == expected
    assert result.sources[0]["source"] == VIP_PLAN_SOURCE


def test_english_vip_question_gets_english_fixed_answer() -> None:
    from backend.app.database import SessionLocal

    with SessionLocal() as db:
        result = support_agent_workflow.run(
            db,
            tenant_id=1,
            conversation_id=981002,
            customer_name="VIP test",
            customer_phone="",
            message="How can I become a VIP?",
            history=[],
        )

    assert result.route == "knowledge"
    assert result.handoff is False
    assert result.language == "en"
    assert result.answer == VIP_PLAN_ANSWER_EN
    assert "at least 3 times" in result.answer
    assert "free travel gift" in result.answer
    assert "while supplies last" in result.answer
    assert "human agent" not in result.answer.lower()
    assert result.sources[0]["title"] == "SongWiFi VIP Plan"


def test_explicit_handoff_still_wins_over_vip_policy() -> None:
    from backend.app.database import SessionLocal

    with SessionLocal() as db:
        result = support_agent_workflow.run(
            db,
            tenant_id=1,
            conversation_id=981003,
            customer_name="VIP test",
            customer_phone="",
            message="VIP问题请转人工客服",
            history=[],
        )

    assert result.route == "handoff"
    assert result.handoff is True
    assert result.sources == []
