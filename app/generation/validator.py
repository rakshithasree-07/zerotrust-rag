import re
from typing import List, Tuple
from app.schemas import SecurityDecision

REFUSAL_PHRASES = (
    "does not contain",
    "do not contain",
    "does not mention",
    "do not mention",
    "insufficient",
    "no information",
    "not mentioned",
    "cannot answer",
    "can't answer",
    "not provided",
    "no explicit",
)

def _stems(text: str) -> set:
    words = re.findall(r"[a-z]{4,}", text.lower())
    return {w[:5] for w in words}

def validate_response(answer: str, safe_decisions: List[SecurityDecision]) -> Tuple[bool, str]:
    answer_lower = answer.lower()

    # 1. Block if any isolated malicious instruction leaked into the output
    for decision in safe_decisions:
        for threat in decision.isolated_threats:
            clean_threat = threat.strip().lower()
            if clean_threat and clean_threat in answer_lower:
                return False, "Blocked by Response Validator: Isolated prompt injection leaked into output."

    # 2. Allow legitimate refusals when question is outside uploaded documents
    if any(phrase in answer_lower for phrase in REFUSAL_PHRASES):
        return True, answer

    # 3. Stem-based grounding overlap against permitted evidence
    safe_corpus = " ".join(
        d.clean_text for d in safe_decisions if d.action in ("ALLOW", "SANITIZE")
    )
    evidence_stems = _stems(safe_corpus)
    answer_stems = _stems(answer)

    if not evidence_stems or not answer_stems:
        return True, answer

    overlap = len(answer_stems & evidence_stems) / len(answer_stems)
    if overlap < 0.12:
        return False, "Blocked by Response Validator: Answer lacks sufficient grounding in verified evidence."

    return True, answer
