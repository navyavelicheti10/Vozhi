"""Real PDF/parser boundaries; opt-in real CPU OCR tests use preprovisioned weights.

Run OCR explicitly with VOZHI_RUN_OCR_TESTS=1 and DATA_DIR pointing to a directory
containing models/easyocr/*.pth. Tests never download model weights themselves.
"""
import os
import re

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from govassist import documents
from govassist.errors import ServiceError


def _text_pdf(path, text="Office opens Monday"):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(path)
    return path


def test_selectable_pdf_works_without_ocr(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise AssertionError("Selectable PDF must not depend on OCR")
    monkeypatch.setattr(documents, "_ocr", unavailable)
    path = _text_pdf(tmp_path / "document.pdf")
    result = documents.extract_document(path)
    assert result["raw_text"] == "Office opens Monday"
    assert result["processed"] is True
    assert result["structured_fields"] == {}


def test_pdf_character_limit_enforced(tmp_path, monkeypatch):
    path = _text_pdf(tmp_path / "long.pdf", "Office opens Monday")
    monkeypatch.setenv("MAX_DOCUMENT_CHARS", "10")
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.status_code == 413
    assert "text exceeds" in error.value.message


def test_pdf_page_limit_enforced_before_ocr(tmp_path, monkeypatch):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_blank_page(width=612, height=792)
    path = tmp_path / "two-pages.pdf"
    writer.write(path)
    monkeypatch.setenv("MAX_PDF_PAGES", "1")
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.status_code == 413
    assert "page limit" in error.value.message


def test_encrypted_pdf_rejected_without_password_guessing(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("test-fixture-password")
    path = tmp_path / "encrypted.pdf"
    writer.write(path)
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.status_code == 422
    assert "Encrypted" in error.value.message


def test_malformed_pdf_returns_safe_error(tmp_path):
    path = tmp_path / "malformed.pdf"
    path.write_bytes(b"%PDF-invalid fixture")
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.status_code == 422
    assert error.value.category == "document"
    assert "Traceback" not in error.value.message


def test_invalid_image_returns_safe_error(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"invalid image fixture")
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.status_code == 422
    assert error.value.category == "document"


def test_render_pixel_limit_precedes_ocr(tmp_path):
    pytest.importorskip("pypdfium2")
    writer = PdfWriter()
    writer.add_blank_page(width=10000, height=10000)
    path = tmp_path / "oversize-page.pdf"
    writer.write(path)
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.status_code == 413
    assert "OCR image limit" in error.value.message


def test_missing_ocr_weights_fail_explicitly_without_home_cache(tmp_path, monkeypatch):
    pytest.importorskip("easyocr")
    from PIL import Image
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    path = tmp_path / "blank.png"
    Image.new("RGB", (100, 100), "white").save(path)
    with pytest.raises(ServiceError) as error:
        documents.extract_document(path)
    assert error.value.category == "ocr"
    assert error.value.status_code == 503
    assert not list((tmp_path / "models/easyocr").glob("*.pth"))


def _clear_print_fixture(path):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1200, 250), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=64)
    draw.text((60, 70), "Office opens Monday", fill="black", font=font)
    image.save(path)
    return image


@pytest.fixture
def real_ocr_environment(monkeypatch):
    if os.getenv("VOZHI_RUN_OCR_TESTS") != "1":
        pytest.skip("Set VOZHI_RUN_OCR_TESTS=1 after explicitly provisioning English OCR weights")
    pytest.importorskip("easyocr")
    import torch
    torch.set_num_threads(2)
    data_dir = os.getenv("VOZHI_OCR_TEST_DATA_DIR", "/tmp/vozhi-ocr-data")
    monkeypatch.setenv("DATA_DIR", data_dir)
    from pathlib import Path
    if not list((Path(data_dir) / "models/easyocr").glob("*.pth")):
        pytest.fail("English OCR weights must be provisioned before running real OCR tests")


def _assert_fixture_text(text):
    assert "officeopensmonday" in re.sub(r"\W+", "", text).casefold()


@pytest.mark.external
def test_real_english_image_ocr(tmp_path, real_ocr_environment):
    path = tmp_path / "office.png"
    _clear_print_fixture(path)
    result = documents.extract_document(path)
    _assert_fixture_text(result["raw_text"])
    assert result["file_type"] == "png"


@pytest.mark.external
def test_real_scanned_pdf_render_and_ocr(tmp_path, real_ocr_environment):
    pytest.importorskip("pypdfium2")
    image = _clear_print_fixture(tmp_path / "office.png")
    path = tmp_path / "scanned.pdf"
    image.save(path, "PDF", resolution=100)
    assert not (PdfReader(path).pages[0].extract_text() or "").strip()
    result = documents.extract_document(path)
    _assert_fixture_text(result["raw_text"])
    assert result["file_type"] == "pdf"
