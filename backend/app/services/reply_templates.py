from __future__ import annotations

from typing import Literal


Language = Literal["zh-CN", "zh-TW", "en"]


_TEMPLATES: dict[str, dict[str, str]] = {
    "pricing_destination": {
        "zh-CN": "可以查。WiFi 蛋和 eSIM 的价格按目的地不同，你要去哪个国家或地区？",
        "zh-TW": "可以查。WiFi 蛋和 eSIM 的價格按目的地不同，你要去哪個國家或地區？",
        "en": "I can check that. WiFi device and eSIM prices vary by destination. Which country or region are you visiting?",
    },
    "pricing_trip_details": {
        "zh-CN": "可以查。价格按目的地计算，你要去哪个国家或地区？告诉我租用天数，我还能帮你算预计总价。",
        "zh-TW": "可以查。價格按目的地計算，你要去哪個國家或地區？告訴我租用日數，我還能幫你算預計總價。",
        "en": "I can check that. Prices vary by destination, so which country or region are you visiting? Tell me the rental days too and I can estimate the total.",
    },
    "pricing_product_trip": {
        "zh-CN": "可以查。你要 WiFi 蛋还是 eSIM？打算租用几天？",
        "zh-TW": "可以查。你要 WiFi 蛋還是 eSIM？打算租用幾天？",
        "en": "I can check that. Do you need a WiFi device or an eSIM, and for how many days?",
    },
    "pricing_product": {
        "zh-CN": "你要 WiFi 蛋还是 eSIM？确认后我直接查对应价格。",
        "zh-TW": "你要 WiFi 蛋還是 eSIM？確認後我直接查對應價格。",
        "en": "Do you need a WiFi device or an eSIM? I will check the matching price.",
    },    "pricing_period": {
        "zh-CN": "请告诉我租用天数，或取还日期，我就能计算预计总价。",
        "zh-TW": "請告訴我租用日數，或取還日期，我就能計算預計總價。",
        "en": "How many days do you need it for, or what are the pickup and return dates? I can then calculate the estimated total.",
    },
    "support_subject": {
        "zh-CN": "你想了解哪个目的地或产品？告诉我当前问题即可。",
        "zh-TW": "你想了解哪個目的地或產品？告訴我目前的問題即可。",
        "en": "Which destination or product is this about, and what would you like to know?",
    },
    "device_os": {
        "zh-CN": "你使用 iPhone 还是 Android 手机？我会给你对应的安装步骤。",
        "zh-TW": "你使用 iPhone 還是 Android 手機？我會給你對應的安裝步驟。",
        "en": "Are you using an iPhone or an Android phone? I will give you the matching setup steps.",
    },
    "device_model": {
        "zh-CN": "请告诉我手机的准确型号，我帮你核对 eSIM 兼容性。",
        "zh-TW": "請告訴我手機的準確型號，我幫你核對 eSIM 相容性。",
        "en": "What is the exact phone model? I will check its eSIM compatibility.",
    },
    "troubleshooting_symptom": {
        "zh-CN": "现在是连不上设备、已连接但不能上网，还是网速很慢？",
        "zh-TW": "現在是連不上裝置、已連線但不能上網，還是網速很慢？",
        "en": "Can you not connect to the device, are you connected with no internet, or is the connection only slow?",
    },
    "knowledge_gap": {
        "zh-CN": "现有资料无法确认这个细节，已转人工待处理。",
        "zh-TW": "現有資料無法確認這個細節，已轉人工待處理。",
        "en": "The available information does not confirm this detail. This conversation is now waiting for a human agent.",
    },
    "system_failure": {
        "zh-CN": "查询暂时不可用，已转人工待处理。",
        "zh-TW": "查詢暫時不可用，已轉人工待處理。",
        "en": "The lookup is temporarily unavailable. This conversation is now waiting for a human agent.",
    },
    "no_progress": {
        "zh-CN": "仍缺少准确回答所需的关键信息，已转人工待处理。",
        "zh-TW": "仍缺少準確回答所需的關鍵資料，已轉人工待處理。",
        "en": "A required detail is still missing. This conversation is now waiting for a human agent.",
    },
    "no_more_pages": {
        "zh-CN": "已经是最后一页了。",
        "zh-TW": "已經是最後一頁了。",
        "en": "That was the last page.",
    },
}


def reply_template(key: str, language: str) -> str:
    values = _TEMPLATES[key]
    selected = language if language in {"zh-CN", "zh-TW", "en"} else "zh-TW"
    return values[selected]


__all__ = ["reply_template"]
