"""Download Regulation (EU) 2024/1689 (English) and write data/clauses.json."""
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

from euaiact.corpus import parse_clauses

URL = "https://publications.europa.eu/resource/celex/32024R1689"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "ai_act.txt"
OUT = ROOT / "data" / "clauses.json"


def html_to_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style).*?</\1>", "", page)
    page = re.sub(r"(?i)</(p|div|tr|li|h\d|table)>|<br\s*/?>", "\n", page)
    page = re.sub(r"(?s)<[^>]+>", " ", page)
    lines = (re.sub(r"\s+", " ", html.unescape(l)).strip() for l in page.splitlines())
    return "\n".join(l for l in lines if l)


def main() -> None:
    req = urllib.request.Request(URL, headers={"Accept": "application/xhtml+xml", "Accept-Language": "eng", "User-Agent": "euaiact-ingest/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        page = resp.read().decode("utf-8")
    text = html_to_text(page)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(text, encoding="utf-8")
    clauses = parse_clauses(text)
    OUT.write_text(
        json.dumps([c.model_dump() for c in clauses], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {len(clauses)} clauses to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
