from backend.app.services.web_crawler import FetchResult, extract_html
from backend.app.services.web_search import _domain_allowed


def test_empty_search_allowlist_does_not_allow_any_site():
    assert not _domain_allowed("unverified.example", [])
    assert _domain_allowed("support.shop.example", ["shop.example"])
    assert not _domain_allowed("shop.example.attacker.test", ["shop.example"])


def test_faq_answers_inside_accordion_divs_are_not_lost():
    page, _ = extract_html(FetchResult(
        url="https://shop.example/faq", content_type="text/html", encoding="utf-8",
        body=b'<html><main><h2>How do I return the device?</h2><div class="accordion"><div class="answer"><span>Return it to the original collection desk during its published opening hours.</span></div></div></main></html>',
    ))
    assert page is not None
    assert "Return it to the original collection desk" in page.content


def test_jsonld_faq_keeps_question_and_answer_without_running_scripts():
    page, _ = extract_html(FetchResult(
        url="https://shop.example/faq", content_type="text/html", encoding="utf-8",
        body=b'<html><head><script type="application/ld+json">{"@type":"FAQPage","mainEntity":[{"@type":"Question","name":"Where is the return desk?","acceptedAnswer":{"@type":"Answer","text":"<p>The return desk is next to the collection desk.</p>"}}]}</script><script>unsafe()</script></head><body><main><h1>Frequently asked questions</h1></main></body></html>',
    ))
    assert page is not None
    assert "Where is the return desk?" in page.content
    assert "The return desk is next to the collection desk." in page.content
    assert "unsafe()" not in page.content
    assert page.metadata["structured_faq_count"] == 1
