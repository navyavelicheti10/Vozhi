"""Exercise six real API scenarios; reports unavailable capabilities without fabricating results."""
import argparse
import io
import json
import time
from pathlib import Path

import requests

from govassist.config import get_settings


def sample_pdf():
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 50 700 Td (The service office opens on Monday.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=get_settings().api_base_url)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    client = requests.Session()
    rows = []

    def chat(label, query, **kwargs):
        start = time.perf_counter()
        response = client.post(base + "/chat", timeout=180, **({"json": {"query": query}} if not kwargs else kwargs))
        data = response.json()
        row = {"scenario": label, "http_status": response.status_code, "latency_ms": round((time.perf_counter()-start)*1000, 3),
               "answer": data.get("answer", data.get("detail", "")), "match_count": len(data.get("matches", [])),
               "sources": data.get("sources", []), "warnings": data.get("warnings", []), "eligibility": data.get("eligibility", [])}
        rows.append(row)
        return data

    chat("normal_scheme", "Find farmer schemes")
    chat("multiple_conditions", "I am a farmer. I live in Tamil Nadu. My annual income is 200000. Find schemes for me.")
    chat("tamil", "விவசாயிகளுக்கான திட்டங்கள் என்ன?")
    chat("document", "", data={"query": "When does the service office open?"}, files={"file": ("demo.pdf", sample_pdf(), "application/pdf")})
    chat("insufficient_evidence", "government schemes for glorpzqx")
    first = chat("personalized_eligibility", "I am 30 years old. I am a farmer. Check farmer scheme eligibility.")
    # Demonstrate explicit profile consent/reset against the actual returned session.
    if sid := first.get("session_id"):
        endpoint = base + f"/api/sessions/{sid}/profile"
        enabled = client.post(endpoint, json={"opt_in": True, "profile": {"age": 30, "occupation": "farmer"}}, timeout=10)
        cleared = client.delete(endpoint, timeout=10)
        rows[-1]["profile_opt_in_http_status"] = enabled.status_code
        rows[-1]["profile_reset_http_status"] = cleared.status_code
    report = {"boundary": "Real HTTP calls; no provider mocks. Unconfigured services are reported as unavailable. Corpus eligibility remains UNVERIFIED without reviewed rules.", "scenarios": rows}
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
