"""Build corpus/emergency-procedures-v1.pdf without third-party PDF writers.

The handbook ships one PDF so the ingest path for PDFs is exercised in tests.
Metadata (doc_id, effective date, ...) lives in the PDF document-info dictionary.
Run: python scripts/make_pdf.py
"""

from __future__ import annotations

from pathlib import Path

LINES = [
    "# Emergency Procedures",
    "",
    "## Fire",
    "If a fire alarm sounds, staff stop service immediately and direct guests to the nearest marked exit.",
    "The manager on duty checks restrooms and the walk-in cooler before leaving the building.",
    "",
    "## Assembly point",
    "All staff and guests gather at the assembly point in the north parking lot.",
    "The manager on duty takes a head count of staff using the shift schedule.",
    "",
    "## Power outage",
    "During a power outage, staff stop seating new guests and turn on the battery lanterns stored behind the host stand.",
    "Refrigerated food that stays above 41 degrees Fahrenheit for more than 4 hours is discarded.",
]

META = {
    "/Title": "Emergency Procedures",
    "/DocId": "emergency-procedures-v1",
    "/PolicyId": "emergency-procedures",
    "/Version": "1",
    "/EffectiveDate": "2025-12-01",
    "/Owner": "Risk",
}


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build(path: Path) -> None:
    ops = ["BT", "/F1 10 Tf", "12 TL", "40 760 Td"]
    for line in LINES:
        ops.append(f"({_esc(line)}) Tj T*")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    info = "<< " + " ".join(f"{k} ({_esc(v)})" for k, v in META.items()) + " >>"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        info.encode("latin-1"),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info {len(objs)} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "corpus" / "emergency-procedures-v1.pdf"
    build(target)
    print(f"wrote {target}")
