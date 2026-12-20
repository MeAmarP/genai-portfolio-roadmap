"""Parse Regulation (EU) 2024/1689 plain text into one Clause per paragraph/point."""
import re

from euaiact.schemas import Clause

_ARTICLE = re.compile(r"^Article\s+(\d+)\s*$")
_ANNEX = re.compile(r"^ANNEX\s+([IVXL]+)\s*$")
_NUMBERED = re.compile(r"^\(?(\d+)[.)](?:\s+(.*))?$")
_SECTION = re.compile(r"^Section\s+([A-Z])\s*[.—–-]")
_SIGNATURE = re.compile(r"^Done at\b")
_CHAPTER = re.compile(r"^(CHAPTER|SECTION)\s+[IVXL\d]+\s*$")


def parse_clauses(text: str) -> list[Clause]:
    clauses: list[Clause] = []
    base: str | None = None  # "Article 6" or "Annex III"
    is_annex = False
    # (marker, lines) where marker is None for the unnumbered preamble/body
    parts: list[tuple[int | None, list[str]]] = []
    skip_title = False
    section: str | None = None

    def flush() -> None:
        if base is None:
            return
        numbered = [p for p in parts if p[0] is not None]
        if numbered:
            for n, lines in numbered:
                body = " ".join(lines).strip()
                if is_annex:
                    sec = f", Section {section}" if section else ""
                    ref = f"{base}{sec}, point {n}"
                else:
                    ref = f"{base}({n})"
                if body:
                    clauses.append(Clause(ref=ref, text=body))
        else:
            body = " ".join(" ".join(l) for _, l in parts).strip()
            if body:
                ref = f"{base}, Section {section}" if section else base
                clauses.append(Clause(ref=ref, text=body))

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _SIGNATURE.match(line):  # signature block ends the last article; footnotes follow
            flush()
            base = None
            parts = []
            continue
        m_art, m_annex = _ARTICLE.match(line), _ANNEX.match(line)
        if m_art or m_annex:
            flush()
            if m_art:
                base, is_annex = f"Article {m_art.group(1)}", False
            else:
                base, is_annex = f"Annex {m_annex.group(1)}", True
            parts = [(None, [])]
            section = None
            skip_title = True  # the next line is the heading's title
            continue
        if _CHAPTER.match(line):
            flush()
            base = None
            parts = []
            skip_title = True
            continue
        if base is None:
            continue
        m_sec = _SECTION.match(line) if is_annex else None
        if m_sec:
            flush()
            section = m_sec.group(1)
            parts = [(None, [])]
            continue
        if skip_title:
            skip_title = False
            if not _NUMBERED.match(line):
                # Annex headings may carry a one-line title; Articles a title.
                # An unnumbered article with no title would lose its first line,
                # but regulation articles always have one.
                continue
        m = _NUMBERED.match(line)
        if m:
            last = max((p[0] for p in parts if p[0] is not None), default=0)
            n = int(m.group(1))
            if n > last if is_annex else n == last + 1:
                parts.append((n, [m.group(2)] if m.group(2) else []))
                continue
        parts[-1][1].append(line)
    flush()
    return clauses
