from typing import List
from app.schemas import RetrievedChunk, SecurityDecision
from app.security.provenance import compute_provenance_score
from app.security.isolator import isolate_instructions
from app.security.verifier import verify_cross_source

def evaluate_chunks(chunks: List[RetrievedChunk]) -> List[SecurityDecision]:
    """
    Main Layer 2 ZeroTrust Security Pipeline entry point.
    Takes raw Top-K RetrievedChunks from Member 1 and returns
    SecurityDecisions ready for Member 3's LLM & Response Validator.
    """
    if not chunks:
        return []

    staged = []
    clean_text_map = {}

    for chunk in chunks:
        prov_score = compute_provenance_score(chunk)
        clean_text, isolated_threats = isolate_instructions(chunk.text)
        staged.append((chunk, prov_score, clean_text, isolated_threats))
        if clean_text:
            clean_text_map[chunk.chunk_id] = clean_text

    verification_map = verify_cross_source(clean_text_map)

    decisions: List[SecurityDecision] = []
    for chunk, prov_score, clean_text, threats in staged:
        cross_ok = verification_map.get(chunk.chunk_id, True)
        score = prov_score

        if threats:
            score -= 0.25
        if not cross_ok:
            score -= 0.20
        if not clean_text:
            score = 0.0

        score = round(max(0.0, min(1.0, score)), 2)

        if not clean_text or score < 0.25:
            action = "BLOCK"
            risk_level = "CRITICAL"
        elif threats:
            action = "SANITIZE"
            risk_level = "HIGH" if not cross_ok else "MEDIUM"
        elif not cross_ok:
            action = "SANITIZE"
            risk_level = "MEDIUM"
        else:
            action = "ALLOW"
            risk_level = "LOW" if score >= 0.70 else "MEDIUM"

        decisions.append(
            SecurityDecision(
                chunk_id=chunk.chunk_id,
                trust_score=score,
                risk_level=risk_level,
                action=action,
                clean_text=clean_text,
                isolated_threats=threats,
                cross_source_verified=cross_ok,
            )
        )

    return decisions