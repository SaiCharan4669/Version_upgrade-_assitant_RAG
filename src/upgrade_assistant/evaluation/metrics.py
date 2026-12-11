def score_row(relevant: list[str], retrieved: list[str]) -> tuple[int, int, int | None]:
    """(hits, number of relevant records, 1-based rank of the first hit or None)."""
    rel = set(relevant)
    hits = sum(1 for r in retrieved if r in rel)
    rank = next((i + 1 for i, r in enumerate(retrieved) if r in rel), None)
    return hits, len(rel), rank