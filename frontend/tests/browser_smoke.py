"""Optional real-browser smoke against running Vozhi services; no network mocks.

Run from the repository root with the backend's optional Playwright dependency.
Use a fresh, disposable backend data directory and disable external provider keys.
VOZHI_BROWSER_URL defaults to http://127.0.0.1:3015. Set
PLAYWRIGHT_CHROMIUM_EXECUTABLE when using an existing Chromium installation.
"""
import json
import os
from pathlib import Path
import tempfile

from playwright.sync_api import expect, sync_playwright
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject


def write_document(path):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 50 700 Td (Office opens Monday at 9 AM.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(path)


def main():
    url = os.getenv("VOZHI_BROWSER_URL", "http://127.0.0.1:3015").rstrip("/")
    checks, page_errors, console_errors = [], [], []
    with sync_playwright() as playwright, tempfile.TemporaryDirectory(prefix="vozhi-browser-") as folder:
        options = {"headless": True}
        if executable := os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE"):
            options["executable_path"] = executable
        browser = playwright.chromium.launch(**options)
        context = browser.new_context()
        page = context.new_page()
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("console", lambda message: console_errors.append({"text": message.text, "url": message.location.get("url", "")}) if message.type == "error" else None)
        page.goto(url, wait_until="networkidle")
        question = page.get_by_role("textbox", name="Your question")
        send = page.get_by_role("button", name="Send question", exact=True)
        preference = page.get_by_role("checkbox", name="Remember eligibility details")
        expect(question).to_be_visible()
        expect(preference).to_be_enabled()
        session_id = page.evaluate("localStorage.getItem('vozhi-active-session')")
        assert session_id
        assert any(cookie["name"] == "vozhi_visitor" and cookie["httpOnly"] for cookie in context.cookies())
        checks.append("startup_and_http_only_session_cookie")

        def chat(text):
            question.fill(text)
            send.click()
            expect(question).to_be_enabled(timeout=30_000)
            expect(preference).to_be_enabled()

        def api(path):
            response = context.request.get(url + path)
            assert response.ok, (response.status, path)
            return response.json()

        chat("hello")
        assert "Hello." in page.locator("div.prose").last.inner_text()
        sessions = api("/api/sessions")
        assert len(sessions) == 1 and sessions[0]["id"] == session_id
        assert len(api(f"/api/sessions/{session_id}")["messages"]) == 2
        checks.append("real_streaming_chat_and_atomic_history")

        page.reload(wait_until="networkidle")
        expect(question).to_be_visible()
        expect(preference).to_be_enabled()
        assert page.evaluate("localStorage.getItem('vozhi-active-session')") == session_id
        assert len(api("/api/sessions")) == 1
        assert "Hello." in page.locator("div.prose").last.inner_text()
        checks.append("reload_restores_same_owned_conversation")

        preference.click()
        expect(preference).to_be_checked()
        expect(preference).to_be_enabled()
        assert api(f"/api/sessions/{session_id}/profile")["enabled"] is True
        chat("I am 30 years old and I live in Tamil Nadu")
        profile = api(f"/api/sessions/{session_id}/profile")["profile"]
        assert profile["age"] == 30 and profile["state"] == "Tamil Nadu", profile
        preference.click()
        expect(preference).not_to_be_checked()
        expect(preference).to_be_enabled()
        cleared = api(f"/api/sessions/{session_id}/profile")
        assert cleared["enabled"] is False
        assert not any(value is not None for value in cleared["profile"].values())
        assert len(api(f"/api/sessions/{session_id}")["messages"]) == 4
        checks.append("profile_opt_in_extraction_and_clear_preserves_chat")

        document = Path(folder) / "office-hours.pdf"
        write_document(document)
        page.locator('input[type="file"]').set_input_files(str(document))
        chat("When does the office open?")
        answer = page.locator("div.prose").last.inner_text()
        assert "Office opens Monday at 9 AM." in answer and "[Source: Uploaded document]" in answer
        assert "answer generation is unavailable" in answer
        assert len(api(f"/api/sessions/{session_id}")["messages"]) == 6
        checks.append("uploaded_pdf_reaches_real_workflow_and_honest_provider_fallback")

        invalid = Path(folder) / "invalid.exe"
        invalid.write_bytes(b"invalid")
        page.locator('input[type="file"]').set_input_files(str(invalid))
        expect(page.get_by_role("status")).to_contain_text("Choose a PDF or an image")
        assert len(api(f"/api/sessions/{session_id}")["messages"]) == 6
        checks.append("unsupported_upload_rejected_without_new_turn")

        question.fill("hello")
        with page.expect_response(lambda response: response.url.endswith("/chat/stream") and response.status == 200) as response_info:
            question.evaluate("""element => {
              for (let i = 0; i < 2; i++) element.dispatchEvent(new KeyboardEvent('keydown', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
            }""")
        events = [json.loads(line) for line in response_info.value.body().splitlines() if line.strip()]
        assert events[-1]["type"] == "final"
        expect(question).to_be_enabled(timeout=30_000)
        assert len(api(f"/api/sessions/{session_id}")["messages"]) == 8
        checks.append("rapid_enter_cannot_create_duplicate_turns")

        outsider = browser.new_context()
        assert outsider.request.get(url + "/api/sessions").json() == []
        assert outsider.request.get(url + f"/api/sessions/{session_id}").status == 404
        outsider.close()
        checks.append("separate_browser_owner_cannot_read_history")

        # The documented GET profile contract returns 404 for a new unsaved chat.
        expected_console = [error for error in console_errors if "404" in error["text"] and error["url"].endswith("/profile")]
        unexpected_console = [error for error in console_errors if error not in expected_console]
        assert not page_errors, page_errors
        assert not unexpected_console, unexpected_console
        browser.close()
        print(json.dumps({"checks": checks, "passed": len(checks), "page_errors": page_errors,
                          "unexpected_console_errors": unexpected_console, "expected_profile_404": len(expected_console)}, indent=2))


if __name__ == "__main__":
    main()
