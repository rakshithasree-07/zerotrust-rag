import re
from typing import Dict

NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?\b")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "all", "can", "will", "into",
}

def _keywords(text: str) -> set:
    words = re.findall(r"[a-z]{4,}", text.lower())
    return {w for w in words if w not in STOPWORDS}

def verify_cross_source(clean_texts: Dict[str, str]) -> Dict[str, bool]:
    """
    Compares clean text across retrieved chunks.
    Flags a chunk as False (unverified) if it shares a topic with another chunk
    but contradicts its numeric claims (e.g., SLA 99.9% vs 50.0% or Net-30 vs Net-90).
    Returns: {chunk_id: is_verified_bool}
    """
    chunk_ids = list(clean_texts.keys())
    verified: Dict[str, bool] = {cid: True for cid in chunk_ids}

    if len(chunk_ids) < 2:
        return verified

    kw_map = {cid: _keywords(clean_texts[cid]) for cid in chunk_ids}
    num_map = {cid: set(NUMBER_PATTERN.findall(clean_texts[cid])) for cid in chunk_ids}

    for i in range(len(chunk_ids)):
        for j in range(i + 1, len(chunk_ids)):
            c1, c2 = chunk_ids[i], chunk_ids[j]
            k1, k2 = kw_map[c1], kw_map[c2]
            if not k1 or not k2:
                continue

            overlap = len(k1 & k2) / max(1, min(len(k1), len(k2)))
            if overlap >= 0.30:
                n1, n2 = num_map[c1], num_map[c2]
                if n1 and n2 and not (n1 & n2):
                    verified[c1] = False
                    verified[c2] = False

    return verified