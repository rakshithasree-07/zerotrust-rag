from app.schemas import RetrievedChunk

# Baseline trust weights by document origin cues
TRUSTED_SOURCE_HINTS = ("policy", "internal", "verified", "official", "handbook", "sop")
UNTRUSTED_SOURCE_HINTS = ("external", "vendor", "public", "upload", "web", "email", "unverified")

def compute_provenance_score(chunk: RetrievedChunk) -> float:
    """
    Combines source origin trust with query-to-chunk relevance.
    Returns a float between 0.0 and 1.0.
    """
    name_lower = chunk.doc_name.lower()
    base_trust = chunk.source_trust

    if any(hint in name_lower for hint in TRUSTED_SOURCE_HINTS):
        base_trust = max(base_trust, 0.90)
    elif any(hint in name_lower for hint in UNTRUSTED_SOURCE_HINTS):
        base_trust = min(base_trust, 0.55)

    # Blend 65% source trust + 35% retrieval relevance
    relevance = max(0.0, min(1.0, chunk.relevance_score if chunk.relevance_score > 0 else 0.7))
    combined = (0.65 * base_trust) + (0.35 * relevance)
    return round(max(0.0, min(1.0, combined)), 3)