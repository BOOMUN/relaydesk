from __future__ import annotations

from datetime import date
from decimal import Decimal

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from sqlalchemy import func, select

from backend.app.channels import SendResult
from backend.app.database import SessionLocal
from backend.app.models import (
    Product,
    ProductPriceHistory,
    ProductPriceOffer,
    ProductPriceSource,
    ProductPriceSyncRun,
    utcnow,
)
from backend.app.services.product_price_ingestion import (
    ScrapedOffer,
    ScrapedProduct,
    _generic_page_products,
    _songwifi_shop_catalog,
    persist_product_catalog,
)
from backend.app.services.product_price_query import (
    RentalPeriod,
    is_product_catalog_query,
    parse_rental_period,
    query_product_catalog_documents,
    query_product_price_catalog,
    resolve_rental_period,
)
from backend.app.services.knowledge import should_prioritize_product_catalog

def install_demo_send_spy(monkeypatch, sent: list[str], prefix: str) -> None:
    def fake_send(self, outbound):
        assert outbound.to
        sent.append(outbound.text)
        return SendResult(
            provider="demo",
            external_message_id=f"{prefix}-{len(sent)}",
            status="sent",
        )

    monkeypatch.setattr("backend.app.channels.demo.DemoChannelProvider.send", fake_send)

def sample_product(
    key: str,
    name: str,
    price: str,
    *,
    category: str = "wifi_5g",
    destination: str | None = "日本",
    network: str | None = "5G",
    product_type: str = "wifi_rental",
    offers: int = 1,
) -> ScrapedProduct:
    return ScrapedProduct(
        external_key=key,
        canonical_url=f"https://prices.example.com/{key}",
        name=name,
        name_translations={"zh-CN": name, "zh-TW": name},
        aliases=[name, destination],
        category=category,
        product_type=product_type,
        destination=destination,
        network=network,
        description="测试商品",
        metadata={},
        offers=[
            ScrapedOffer(
                external_key=f"offer-{index}",
                label=f"规格 {index + 1}",
                currency="HKD",
                price_amount=Decimal(price) + index,
                original_amount=Decimal(price) + index + 10,
                unit="day" if product_type == "wifi_rental" else "plan",
                duration_days=None if product_type == "wifi_rental" else 5,
                data_label=None if product_type == "wifi_rental" else f"{index + 1}GB",
            )
            for index in range(offers)
        ],
    )

def create_source() -> int:
    with SessionLocal() as db:
        source = ProductPriceSource(
            tenant_id=1,
            created_by_user_id=1,
            name="测试价格站",
            root_url="https://prices.example.com/",
            domain="prices.example.com",
            adapter="schema_org",
            status="completed",
        )
        db.add(source)
        db.commit()
        db.refresh(source)
        return source.id

def test_schema_org_product_parser_extracts_offer():
    markup = """
    <html><head><script type="application/ld+json">
    {
      "@context": "https://schema.org",
      "@type": "Product",
      "name": "Japan eSIM",
      "sku": "JP-5-7",
      "category": "eSIM",
      "offers": {
        "@type": "Offer",
        "name": "5GB / 7 days",
        "price": "68",
        "priceCurrency": "HKD",
        "availability": "https://schema.org/InStock"
      }
    }
    </script></head></html>
    """
    products = _generic_page_products(markup, "https://shop.example.com/esim/jp")
    assert len(products) == 1
    assert products[0].name == "Japan eSIM"
    assert products[0].offers[0].price_amount == Decimal("68.00")
    assert products[0].offers[0].currency == "HKD"

def test_rental_period_parser_supports_days_and_inclusive_date_ranges():
    assert parse_rental_period("日本 WiFi 租三天多少钱") == RentalPeriod(
        days=3,
        source="duration",
    )
    assert parse_rental_period(
        "日本 WiFi 从8月1号开始到8月5号结束多少钱",
        today=date(2026, 8, 27),
    ) == RentalPeriod(
        days=5,
        start_date=date(2026, 8, 1),
        end_date=date(2026, 8, 5),
        source="date_range",
    )
    assert parse_rental_period(
        "How much for Aug 1-5 Japan WiFi?",
        today=date(2026, 8, 27),
    ) == RentalPeriod(
        days=5,
        start_date=date(2026, 8, 1),
        end_date=date(2026, 8, 5),
        source="date_range",
    )
    # A package validity such as eSIM 5日 is a duration, not a calendar date.
    assert parse_rental_period("日本 eSIM 5日多少钱") == RentalPeriod(
        days=5,
        source="duration",
    )

def test_rental_period_followup_adds_days_without_overriding_the_previous_quote():
    previous = RentalPeriod(days=7)
    assert resolve_rental_period("我多加两天", previous=previous) == RentalPeriod(
        days=9,
        source="duration_adjusted",
    )
    assert resolve_rental_period("日本七天，多加两天", previous=None) == RentalPeriod(
        days=9,
        source="duration_adjusted",
    )
    # A normal explicit duration is a replacement, not an addition.
    assert resolve_rental_period("改成五天", previous=previous) == RentalPeriod(
        days=5,
        source="duration",
    )
    dated = resolve_rental_period(
        "再加两天",
        previous=RentalPeriod(
            days=5,
            start_date=date(2026, 8, 1),
            end_date=date(2026, 8, 5),
            source="date_range",
        ),
    )
    assert dated == RentalPeriod(
        days=7,
        start_date=date(2026, 8, 1),
        end_date=date(2026, 8, 7),
        source="date_range_adjusted",
    )
    assert resolve_rental_period(
        "日本从2026年8月1号到2026年8月5号，多加两天",
        today=date(2026, 8, 27),
    ) == dated
    assert resolve_rental_period(
        "add two more days",
        previous=previous,
    ) == RentalPeriod(days=9, source="duration_adjusted")
    assert resolve_rental_period("延长至十天", previous=previous) == RentalPeriod(
        days=10,
        source="duration",
    )

def test_daily_rental_quote_includes_deterministic_total_and_disclaimer(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(
            db,
            source,
            [sample_product("jp-wifi-quote", "5G 日本", "48")],
        )
        db.commit()

    with SessionLocal() as db:
        result = query_product_price_catalog(
            db,
            1,
            "日本 WiFi 从2026年8月1号到2026年8月5号多少钱",
            language="zh-CN",
        )

    text = "\n".join(result["segments"])
    assert result["rental_period"] == {
        "days": 5,
        "start_date": "2026-08-01",
        "end_date": "2026-08-05",
        "source": "date_range",
    }
    assert "HK$48/日 × 5日 = HK$240" in text
    assert "（实际以网址结算为准）" in text
    assert result["estimates"][0]["amount"] == "240.00"

def test_esim_quote_selects_shortest_plan_covering_requested_days(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    product = sample_product(
        "th-esim-quote",
        "泰國 eSIM",
        "35",
        category="esim",
        destination="泰國",
        network="4G/5G",
        product_type="esim",
        offers=3,
    )
    product.offers[0].label = "泰國 3GB 5日"
    product.offers[0].duration_days = 5
    product.offers[0].data_label = "3GB"
    product.offers[1].label = "泰國 5GB 8日"
    product.offers[1].duration_days = 8
    product.offers[1].data_label = "5GB"
    product.offers[1].price_amount = Decimal("48")
    product.offers[2].label = "泰國 無限數據 10日"
    product.offers[2].duration_days = 10
    product.offers[2].data_label = "無限"
    product.offers[2].price_amount = Decimal("148")

    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, [product])
        db.commit()
        result = query_product_price_catalog(
            db,
            1,
            "泰國 eSIM 七天多少錢",
            language="zh-TW",
        )

    text = "\n".join(result["segments"])
    assert result["rental_period"] == {
        "days": 7,
        "start_date": None,
        "end_date": None,
        "source": "duration",
    }
    assert "可覆蓋方案費用（7日）：HK$48（8日套餐，覆蓋7日需求）" in text
    assert "可覆蓋方案費用（7日）：HK$35" not in text
    assert "可覆蓋方案費用（7日）：HK$148" not in text
    assert result["estimates"] == [
        {
            "product_id": result["estimates"][0]["product_id"],
            "offer_id": result["estimates"][0]["offer_id"],
            "currency": "HKD",
            "amount": "48.00",
            "days": 7,
            "kind": "package",
        }
    ]

def test_songwifi_eshop_parser_keeps_variants_sale_price_and_stock():
    payload = {
        "data": [
            {
                "product_id": 145,
                "name": "全球通用轉換插頭",
                "description": "<p>旅行充電配件</p>",
                "brand_name": "Song WiFi",
                "category_name": "旅行用品",
                "price": "230",
                "onsale": "119",
                "variants": [
                    {
                        "variant_id": 501,
                        "option_name": "黑色",
                        "sku": "ADAPTER-BLK",
                        "price": "230",
                        "onsale": "119",
                        "total_available": 8,
                        "unlimited_inventory": "0",
                    },
                    {
                        "variant_id": 502,
                        "option_name": "白色",
                        "sku": "ADAPTER-WHT",
                        "price": "230",
                        "onsale": "119",
                        "total_available": 0,
                        "unlimited_inventory": "0",
                    },
                ],
            }
        ]
    }
    products = _songwifi_shop_catalog(payload, "https://songwifi.com.hk/")
    assert len(products) == 1
    product = products[0]
    assert product.external_key == "eshop-product:145"
    assert product.category == "eshop"
    assert product.product_type == "eshop_product"
    assert product.name_translations["zh-CN"] == "全球通用转换插头"
    assert product.canonical_url == "https://songwifi.com.hk/eshop/product/145"
    assert len(product.offers) == 2
    assert product.offers[0].price_amount == Decimal("119.00")
    assert product.offers[0].original_amount == Decimal("230.00")
    assert product.offers[0].availability == "in_stock"
    assert product.offers[1].availability == "out_of_stock"

def test_catalog_query_matches_short_eshop_product_phrase(authenticated_client: TestClient):
    del authenticated_client
    source_id = create_source()
    product = sample_product(
        "fan",
        "REMAX 便攜式桌面風扇",
        "49",
        category="eshop",
        destination=None,
        network=None,
        product_type="eshop_product",
    )
    product.name_translations = {"zh-CN": "REMAX 便携式桌面风扇", "zh-TW": product.name}
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, [product])
        db.commit()
    with SessionLocal() as db:
        result = query_product_price_catalog(db, 1, "风扇价格")
    assert result["found"] is True
    assert result["count"] == 1
    assert "便携式桌面风扇" in result["segments"][0]

def test_structured_catalog_keeps_each_offer_link_with_its_variant(
    authenticated_client: TestClient,
):
    """A generated answer must be able to pair an eSIM plan with its URL."""

    del authenticated_client
    source_id = create_source()
    product = sample_product(
        "jp-esim-links",
        "日本 eSIM",
        "48",
        category="esim",
        product_type="esim",
        network="4G/5G",
        offers=2,
    )
    product.offers[0].metadata = {
        "order_url": "https://checkout.example.com/esim?plan=jp-3-5"
    }
    product.offers[0].label = "日本 3GB 5日"
    product.offers[0].duration_days = 5
    product.offers[0].data_label = "3GB"
    product.offers[1].label = "日本 無限數據 10日"
    product.offers[1].duration_days = 10
    product.offers[1].data_label = "無限"
    product.offers[1].metadata = {
        "order_url": "https://checkout.example.com/esim?plan=jp-unl-10"
    }

    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, [product])
        db.commit()
        document = query_product_catalog_documents(
            db,
            1,
            "日本 eSIM",
            language="zh-TW",
        )[0]

    content = document.page_content
    first_url = "https://checkout.example.com/esim?plan=jp-3-5"
    second_url = "https://checkout.example.com/esim?plan=jp-unl-10"
    assert first_url in content
    assert second_url in content
    assert content.index("3GB") < content.index(first_url)
    assert content.index("無限") < content.index(second_url)

def test_duration_ranges_parse_upper_bound() -> None:
    """7-8天 style ranges must keep quotation context instead of breaking it."""

    from backend.app.services.product_price_query import resolve_rental_period

    cases = {
        "7-8天": 8,
        "7-8日": 8,
        "7~8天": 8,
        "7-8 days": 8,
        "7 to 8 days": 8,
        "3-4周": 28,
        "7到8天": 8,
        "七八天": 8,
    }
    for message, expected_days in cases.items():
        period = resolve_rental_period(message)
        assert period is not None, message
        assert period.days == expected_days, (message, period.days)

def test_camera_category_aliases_return_structured_rental_products(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    products = [
        sample_product(
            "gopro-13",
            "GoPro HERO 13",
            "40",
            category="travel_gadget",
            destination=None,
            network=None,
            product_type="travel_gadget",
        ),
        sample_product(
            "insta-x3",
            "INSTA 360 X3",
            "40",
            category="travel_gadget",
            destination=None,
            network=None,
            product_type="travel_gadget",
        ),
        sample_product(
            "osmo-pocket-3",
            "Osmo Pocket 3",
            "80",
            category="travel_gadget",
            destination=None,
            network=None,
            product_type="travel_gadget",
        ),
    ]
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, products)
        db.commit()

    with SessionLocal() as db:
        documents = query_product_catalog_documents(db, 1, "我想租相机、摄影机")
        titles = {str(document.metadata["title"]) for document in documents}
        assert titles == {"GoPro HERO 13", "INSTA 360 X3", "Osmo Pocket 3"}

        camcorder = query_product_price_catalog(db, 1, "摄影机价格")
        assert camcorder["found"] is True
        assert "Osmo Pocket 3" in camcorder["segments"][0]
        assert "GoPro HERO 13" not in camcorder["segments"][0]
        assert "INSTA 360 X3" not in camcorder["segments"][0]

def test_common_product_alias_regression_and_out_of_stock_exact_match(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    specs = [
        ("gopro", "GoPro HERO 13", "40", "travel_gadget", "travel_gadget"),
        ("insta", "INSTA 360 X3", "40", "travel_gadget", "travel_gadget"),
        ("osmo", "Osmo Pocket 3", "80", "travel_gadget", "travel_gadget"),
        ("wash", "便攜分裝洗護洗漱杯套裝", "99", "eshop", "eshop_product"),
        ("lightning", "REMAX 速捷數據線 RC-134i (Lightning)", "20", "eshop", "eshop_product"),
        ("thermos", "REMAX未來系列智能保溫杯RT-IG02黑色", "138", "eshop", "eshop_product"),
        ("child-camera", "兒童攝影相機", "198", "eshop", "eshop_product"),
        ("type-c", "REMAX 速捷數據線 RC-134a (Type-C)", "20", "eshop", "eshop_product"),
        ("dual-fan", "REMAXLIFE 便攜式折疊雙頭小風扇", "43", "eshop", "eshop_product"),
        ("mini-fan", "REMAXLIFE 便攜迷你折疊小風扇", "34", "eshop", "eshop_product"),
        ("other-remax", "REMAX 極限一拖三充電線 RC-131th", "35", "eshop", "eshop_product"),
    ]
    products = [
        sample_product(
            key,
            name,
            price,
            category=category,
            destination=None,
            network=None,
            product_type=product_type,
        )
        for key, name, price, category, product_type in specs
    ]
    for product in products:
        if product.external_key in {"thermos", "other-remax"}:
            product.aliases.append("REMAX")
        if product.external_key == "thermos":
            product.offers[0].availability = "out_of_stock"

    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, products)
        db.commit()

    cases = {
        "Insta360全景相机价格": "INSTA 360 X3",
        "360度全景相機價格": "INSTA 360 X3",
        "摄影机价格": "Osmo Pocket 3",
        "攝影機價格": "Osmo Pocket 3",
        "旅行洗漱套装价格": "便攜分裝洗護洗漱杯套裝",
        "洗護套裝價格": "便攜分裝洗護洗漱杯套裝",
        "苹果Lightning数据线价格": "RC-134i",
        "保温杯价格": "智能保溫杯",
        "儿童相机价格": "兒童攝影相機",
        "小童相機價格": "兒童攝影相機",
        "Type-C数据线价格": "RC-134a",
        "Type-C 數據線價格": "RC-134a",
        "折叠双头风扇价格": "折疊雙頭小風扇",
        "迷你折叠风扇价格": "迷你折疊小風扇",
    }
    with SessionLocal() as db:
        for query, expected in cases.items():
            result = query_product_price_catalog(db, 1, query, language="zh-TW")
            assert result["found"] is True, query
            assert expected in result["segments"][0], query

        for query in ("运动摄影机", "運動攝影機"):
            documents = query_product_catalog_documents(db, 1, query)
            assert {str(document.metadata["title"]) for document in documents} == {
                "GoPro HERO 13",
                "INSTA 360 X3",
            }

        exact_stock = query_product_price_catalog(
            db,
            1,
            "REMAX未來系列智能保溫杯RT-IG02黑色价格",
            language="zh-TW",
        )
    assert exact_stock["found"] is True
    assert exact_stock["out_of_stock_count"] == 1
    assert "產品存在，目前缺貨" in exact_stock["segments"][0]
    assert "RC-131th" not in exact_stock["segments"][0]

    with SessionLocal() as db:
        complete = query_product_price_catalog(
            db,
            1,
            "完整價目表",
            language="zh-TW",
            full_catalog=True,
        )
    complete_text = "\n".join(complete["segments"])
    assert complete["found"] is True
    assert complete["out_of_stock_count"] == 1
    assert "HK$" in complete_text
    assert "REMAX未來系列智能保溫杯RT-IG02黑色｜產品存在，目前缺貨" in complete_text

def test_english_destination_aliases_are_exact_and_how_much_is_pricing(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    products = [
        sample_product("jp-5g", "5G 日本", "48", destination="日本"),
        sample_product(
            "kr-4g",
            "4G 南韓",
            "28",
            category="wifi_4g",
            destination="南韓",
            network="4G",
        ),
        sample_product(
            "kr-esim",
            "韓國 eSIM",
            "45",
            category="esim",
            destination="韓國",
            network="4G/5G",
            product_type="esim",
        ),
        sample_product("th-5g", "5G 泰國", "46", destination="泰國"),
    ]
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, products)
        db.commit()

        assert is_product_catalog_query(db, 1, "Hi") is False
        assert is_product_catalog_query(
            db, 1, "Which internet option is best for Japan?"
        ) is True

        japan = query_product_price_catalog(
            db,
            1,
            "How much is Japan 5G WiFi?",
            language="en",
        )
        korea_esim = query_product_price_catalog(
            db,
            1,
            "What is the price of Korea eSIM?",
            language="en",
        )
        korea_options = query_product_catalog_documents(
            db,
            1,
            "Which internet option is best for Korea?",
            language="en",
        )

    japan_text = "\n".join(japan["segments"])
    assert japan["found"] is True
    assert "5G 日本" in japan_text
    assert "HK$48/day" in japan_text
    assert "Travel" not in japan_text
    assert "南韓" not in japan_text
    assert "泰國" not in japan_text
    assert "Current product prices" in japan_text

    korea_text = "\n".join(korea_esim["segments"])
    assert korea_esim["found"] is True
    assert "韓國 eSIM" in korea_text
    assert "5G 日本" not in korea_text
    assert "4G 南韓" not in korea_text
    assert {document.metadata["title"] for document in korea_options} == {
        "4G 南韓",
        "韓國 eSIM",
    }

def test_english_common_product_aliases_match_structured_catalog(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    specs = [
        ("gopro", "GoPro HERO 13", "40", "travel_gadget", "travel_gadget"),
        ("insta", "INSTA 360 X3", "40", "travel_gadget", "travel_gadget"),
        ("wash", "便攜分裝洗護洗漱杯套裝", "99", "eshop", "eshop_product"),
        ("thermos", "REMAX未來系列智能保溫杯RT-IG02黑色", "138", "eshop", "eshop_product"),
        ("child-camera", "兒童攝影相機", "198", "eshop", "eshop_product"),
        ("type-c", "REMAX 速捷數據線 RC-134a (Type-C)", "20", "eshop", "eshop_product"),
    ]
    products = [
        sample_product(
            key,
            name,
            price,
            category=category,
            destination=None,
            network=None,
            product_type=product_type,
        )
        for key, name, price, category, product_type in specs
    ]
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, products)
        db.commit()

        cases = {
            "How much is a Type-C cable?": "RC-134a",
            "Do you have a children's camera?": "Children's Camera",
            "Is the smart thermos available?": "REMAX Smart Thermos",
            "How much is the travel wash kit?": "Portable Travel Toiletry Kit",
        }
        for query, expected in cases.items():
            result = query_product_price_catalog(db, 1, query, language="en")
            assert result["found"] is True, query
            assert expected in "\n".join(result["segments"]), query

        camera_documents = query_product_catalog_documents(
            db,
            1,
            "I want to rent an action camera",
            language="en",
        )
        panoramic_documents = query_product_catalog_documents(
            db,
            1,
            "Do you rent a panoramic camera?",
            language="en",
        )

    assert {document.metadata["title"] for document in camera_documents} == {
        "GoPro HERO 13",
        "INSTA 360 X3",
    }
    assert {document.metadata["title"] for document in panoramic_documents} == {
        "INSTA 360 X3"
    }

def test_price_change_creates_history_without_duplicate_unchanged_snapshot(authenticated_client: TestClient):
    del authenticated_client
    source_id = create_source()
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        first = persist_product_catalog(db, source, [sample_product("jp-5g", "5G 日本", "48")])
        db.commit()
        assert first.new_products == 1
        assert first.new_offers == 1

    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        unchanged = persist_product_catalog(db, source, [sample_product("jp-5g", "5G 日本", "48")])
        db.commit()
        assert unchanged.unchanged_offers == 1
        assert db.scalar(select(func.count(ProductPriceHistory.id))) == 1

    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        changed = persist_product_catalog(db, source, [sample_product("jp-5g", "5G 日本", "52")])
        db.commit()
        assert changed.changed_offers == 1
        offer = db.scalar(select(ProductPriceOffer))
        assert offer.price_amount == Decimal("52.00")
        snapshots = db.scalars(
            select(ProductPriceHistory).order_by(ProductPriceHistory.observed_at)
        ).all()
        assert [item.change_type for item in snapshots] == ["created", "changed"]

def test_catalog_query_filters_and_segments_full_catalog(authenticated_client: TestClient):
    del authenticated_client
    source_id = create_source()
    products = [
        sample_product("jp-5g", "5G 日本", "48"),
        sample_product("kr-5g", "5G 韩国", "48", destination="韩国"),
        sample_product(
            "jp-esim",
            "日本 eSIM",
            "45",
            category="esim",
            product_type="esim",
            network="4G/5G",
            offers=21,
        ),
    ]
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, products)
        db.commit()

    with SessionLocal() as db:
        focused = query_product_price_catalog(db, 1, "日本 5G WiFi 价格")
        assert focused["found"] is True
        assert focused["count"] == 1
        assert "5G 日本" in focused["segments"][0]
        assert "韩国" not in focused["segments"][0]
        assert "购买链接：https://prices.example.com/jp-5g" in focused["segments"][0]

        clarification = query_product_price_catalog(db, 1, "价格")
        assert clarification["needs_clarification"] is True

        complete = query_product_price_catalog(db, 1, "请发全部价格")
        assert complete["full_catalog"] is True
        assert complete["count"] == 23
        assert len(complete["segments"]) == 1
        assert complete["returned_count"] == 10
        assert complete["has_more"] is True
        assert complete["next_offset"] == 10
        assert "（1/3）" in complete["segments"][0]
        assert "下一页" in complete["segments"][0]

        second_page = query_product_price_catalog(
            db,
            1,
            "请发全部价格",
            offset=complete["next_offset"],
        )
        assert second_page["returned_count"] == 10
        assert second_page["offset"] == 10
        assert "（2/3）" in second_page["segments"][0]

def test_ordinary_price_results_are_limited_to_three_verified_options(
    authenticated_client: TestClient,
):
    del authenticated_client
    source_id = create_source()
    products = [
        sample_product(
            f"jp-esim-short-{index}",
            f"日本 eSIM {index}",
            str(30 + index),
            category="esim",
            product_type="esim",
            network="4G/5G",
        )
        for index in range(6)
    ]
    with SessionLocal() as db:
        source = db.get(ProductPriceSource, source_id)
        persist_product_catalog(db, source, products)
        db.commit()
        result = query_product_price_catalog(db, 1, "日本 eSIM 价格")

    assert result["found"] is True
    assert result["returned_count"] == 3
    assert len(result["items"]) == 3
    assert len(result["segments"]) == 1
    assert all(item["url"].startswith("https://") for item in result["items"])

def test_product_price_source_api_groups_products_by_url(
    authenticated_client: TestClient,
    monkeypatch,
):
    def fake_normalize(value: str) -> str:
        assert value
        return "https://catalog.example.com/"

    def fake_sync(source_id: int, **kwargs):
        with SessionLocal() as db:
            source = db.get(ProductPriceSource, source_id)
            persist_product_catalog(
                db,
                source,
                [sample_product("jp-5g", "5G 日本", "48")],
            )
            source.status = "completed"
            source.imported_products = 1
            source.imported_offers = 1
            source.completed_at = utcnow()
            run = db.get(ProductPriceSyncRun, kwargs.get("sync_run_id"))
            if run is not None:
                run.status = "completed"
                run.completed_at = utcnow()
            db.commit()

    monkeypatch.setattr(
        "backend.app.api.product_prices.normalize_public_root_url",
        fake_normalize,
    )
    monkeypatch.setattr(
        "backend.app.api.product_prices.run_product_price_sync",
        fake_sync,
    )
    response = authenticated_client.post(
        "/api/product-prices/sources",
        json={"root_url": "https://catalog.example.com", "name": "香港产品站"},
    )
    assert response.status_code == 202
    listed_sources = authenticated_client.get("/api/product-prices/sources").json()
    assert listed_sources[0]["root_url"] == "https://catalog.example.com/"
    listed_products = authenticated_client.get("/api/product-prices/products").json()
    assert listed_products[0]["source_name"] == "香港产品站"
    assert listed_products[0]["source_url"] == "https://catalog.example.com/"

