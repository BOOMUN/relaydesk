"""One-off UI check: login, open AI chat page, send a message, screenshot."""
import pathlib
import sys
import tempfile

from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = pathlib.Path(tempfile.gettempdir()) / "relaydesk_chat_check.png"


def main() -> int:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto("http://127.0.0.1:8000/", wait_until="networkidle")
        page.fill("input[type=email]", "admin@local.test")
        page.fill("input[type=password]", "ChangeMe123!")
        page.click("form.login-form button[type=submit], form.login-form button:has-text('登入'), form.login-form button:has-text('登录')")
        page.wait_for_selector(".sidebar-nav", timeout=20000)

        page.click(".sidebar-nav button:has-text('AI 對話')")
        page.wait_for_selector(".chat-view", timeout=10000)

        page.fill(".chat-composer textarea", "我想租 WiFi 蛋")
        page.click(".chat-composer button[type=submit]")
        page.wait_for_selector(".chat-turn.user", timeout=10000)
        # Wait for the assistant reply bubble (typing indicator replaced by content).
        page.wait_for_selector(".chat-turn.assistant .chat-bubble:not(.chat-typing)", timeout=90000)

        # Follow-up: the agent should now quote Japan prices with a 3-day total.
        page.fill(".chat-composer textarea", "日本 三天")
        page.click(".chat-composer button[type=submit]")
        page.wait_for_function(
            "document.querySelectorAll('.chat-turn.assistant .chat-bubble:not(.chat-typing)').length >= 2",
            timeout=90000,
        )
        # Expand every decision-route log so the screenshot shows them.
        for toggle in page.locator(".chat-decision-toggle").all():
            toggle.click()
        page.wait_for_timeout(800)

        user_turns = page.locator(".chat-turn.user").count()
        ai_turns = page.locator(".chat-turn.assistant .chat-bubble:not(.chat-typing)").count()
        reply_text = page.locator(".chat-turn.assistant .chat-bubble:not(.chat-typing)").last.inner_text()
        log_entries = page.locator(".chat-decision-log li").count()
        error_visible = page.locator(".chat-error").count() > 0 and page.locator(".chat-error").is_visible()
        page.screenshot(path=str(OUT), full_page=True)
        browser.close()

    print(f"user_turns={user_turns} ai_turns={ai_turns} log_entries={log_entries} error={error_visible}")
    print("reply_excerpt=" + reply_text[:200].replace("\n", " "))
    print("screenshot=" + str(OUT))
    return 0 if user_turns >= 1 and ai_turns >= 1 and not error_visible else 1


if __name__ == "__main__":
    sys.exit(main())
