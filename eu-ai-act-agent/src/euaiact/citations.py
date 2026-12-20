from euaiact.schemas import Clause


def filter_citations(cited: list[str], allowed: list[Clause]) -> list[str]:
    """Keep only citations whose ref is in `allowed`, preserving order."""
    refs = {c.ref for c in allowed}
    return [c for c in cited if c in refs]
