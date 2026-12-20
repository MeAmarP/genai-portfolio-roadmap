from euaiact.schemas import Clause


def _normalise(cited: str) -> str:
    s = cited.strip()
    if len(s) >= 2 and s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    return s


def filter_citations(cited: list[str], allowed: list[Clause]) -> list[str]:
    """Keep only citations whose ref is in `allowed`.

    Tolerates whitespace and one pair of surrounding square brackets (prompts
    show refs as "[ref]"); dedupes, preserving order; returns canonical refs.
    """
    refs = {c.ref for c in allowed}
    out: list[str] = []
    for c in cited:
        ref = _normalise(c)
        if ref in refs and ref not in out:
            out.append(ref)
    return out
