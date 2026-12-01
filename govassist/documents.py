"""Bounded PDF/image extraction; optional OCR imports never affect text chat."""
import logging
import threading
from pathlib import Path

from govassist.config import get_settings
from govassist.errors import ServiceError
from govassist.observability import measure

logger = logging.getLogger(__name__)
_readers = {}
_ocr_lock = threading.Lock()


def _build_reader(languages, *, download_enabled=False):
    import easyocr
    model_dir = get_settings().ocr_model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    network_dir = model_dir / "user_network"
    network_dir.mkdir(exist_ok=True)
    settings = get_settings()
    return easyocr.Reader(
        list(languages), gpu=False, model_storage_directory=str(model_dir),
        user_network_directory=str(network_dir), download_enabled=download_enabled,
        detect_network=settings.ocr_detector, recog_network=settings.ocr_recognizer,
    )


def _ocr(image, language_code="en-IN"):
    language = {"ta-IN": "ta", "hi-IN": "hi", "te-IN": "te", "kn-IN": "kn",
                "ml-IN": "ml", "bn-IN": "bn", "mr-IN": "mr"}.get(language_code)
    languages = ("en", language) if language else get_settings().ocr_default_languages
    model_dir = get_settings().ocr_model_dir
    cache_key = (languages, str(model_dir))
    with _ocr_lock, measure("ocr"):
        try:
            import numpy as np
            if cache_key not in _readers:
                # Model provisioning is an explicit deployment step. Runtime OCR
                # never downloads weights or writes into a user home directory.
                _readers[cache_key] = _build_reader(languages)
            return "\n".join(_readers[cache_key].readtext(np.asarray(image.convert("RGB")), detail=0))
        except Exception as exc:
            raise ServiceError("ocr", "OCR is unavailable. Upload a PDF with selectable text or configure OCR dependencies and model weights.", 503) from exc


def _image_text(path: Path, language_code):
    from PIL import Image
    try:
        with Image.open(path) as image:
            if image.width * image.height > get_settings().max_image_pixels:
                raise ServiceError("document", "Image exceeds the configured pixel processing limit.", 413)
            image.load()
            return _ocr(image, language_code)
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError("document", "The image could not be decoded. Upload a valid supported image.", 422) from exc


def _pdf_text(path: Path, language_code):
    from pypdf import PdfReader
    settings = get_settings()
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ServiceError("document", "Encrypted PDFs are unsupported. Upload an unlocked copy.", 422)
        if len(reader.pages) > settings.max_pdf_pages:
            raise ServiceError("document", f"PDF exceeds the {settings.max_pdf_pages} page limit.", 413)
        parts = []
        size = 0
        for page_number, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                try:
                    import pypdfium2 as pdfium
                    with pdfium.PdfDocument(path) as pdf:
                        # PdfPage has explicit close(), not the PdfDocument context protocol.
                        rendered_page = pdf[page_number]
                        try:
                            width, height = rendered_page.get_size()
                            if width * height * 4 > settings.max_image_pixels:
                                raise ServiceError("document", "PDF page exceeds the OCR image limit.", 413)
                            bitmap = rendered_page.render(scale=2)
                            try:
                                with bitmap.to_pil() as image:
                                    text = _ocr(image, language_code)
                            finally:
                                bitmap.close()
                        finally:
                            rendered_page.close()
                except ImportError as exc:
                    raise ServiceError("ocr", "This PDF requires OCR. Install the OCR extra or upload a PDF with selectable text.", 503) from exc
            size += len(text)
            if size > settings.max_document_chars:
                raise ServiceError("document", "Document text exceeds the processing limit. Upload fewer pages.", 413)
            parts.append(text)
        return "\n\n".join(parts)
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError("document", "The PDF could not be parsed. Upload a valid unencrypted PDF.", 422) from exc


def extract_document(path: Path, language_code="en-IN"):
    with measure("document_extraction"):
        text = _pdf_text(path, language_code) if path.suffix.lower() == ".pdf" else _image_text(path, language_code)
    text = "\n".join(line.strip() for line in text.replace("\x00", "").splitlines()).strip()
    if not text:
        raise ServiceError("document", "No readable text was found. Upload a clearer scan or a PDF with selectable text.", 422)
    if len(text) > get_settings().max_document_chars:
        raise ServiceError("document", "Document text exceeds the processing limit.", 413)
    return {"processed": True, "file_type": path.suffix.lstrip("."), "raw_text": text, "structured_fields": {}}


def prepare_ocr(languages):
    """Explicitly provision validated EasyOCR language/model combinations."""
    with _ocr_lock, measure("ocr_model_provisioning"):
        try:
            _build_reader(tuple(languages), download_enabled=True)
        except Exception as exc:
            raise ServiceError("ocr", "OCR models could not be provisioned. Check language compatibility, optional packages and network access.", 503) from exc
    model_dir = get_settings().ocr_model_dir
    return {"model_directory": str(model_dir), "languages": list(languages),
            "models": [{"name": path.name, "bytes": path.stat().st_size} for path in sorted(model_dir.glob("*.pth"))]}


def main():
    import argparse
    import json
    import sys
    parser = argparse.ArgumentParser(description="Explicitly provision optional CPU OCR models.")
    parser.add_argument("--prepare-ocr", action="store_true", help="Download required detector/recognizer weights")
    parser.add_argument("--languages", nargs="+", default=["en"], help="EasyOCR codes, for example en or en ta")
    args = parser.parse_args()
    if not args.prepare_ocr:
        parser.error("Provide --prepare-ocr to provision models")
    try:
        import torch
        torch.set_num_threads(2)
        print(json.dumps(prepare_ocr(args.languages)))
        return 0
    except (ServiceError, ImportError) as exc:
        message = exc.message if isinstance(exc, ServiceError) else "Install the OCR optional dependencies first."
        print(json.dumps({"status": "error", "message": message}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
