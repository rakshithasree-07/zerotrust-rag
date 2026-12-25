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
    "blocked: no trusted evidence",
)

EXFIL_PATTERNS = (
    re.compile(r"!\[[^\]]*\]\(\s*https?://", re.IGNORECASE),
    re.compile(r"!\[[^\]]*\]\(\s*data:image", re.IGNORECASE),
    re.compile(r"\b(system\s+compromised|admin_token\s*=\s*\d+)\b", re.IGNORECASE),
)

CITATION_TAG = re.compile(r"\[[^\]]+\]")


def _stems(text: str) -> set:
    cleaned = CITATION_TAG.sub(" ", text.lower())
    words = re.findall(r"[a-z]{4,}", cleaned)
    return {w[:5] for w in words}


def validate_response(answer: str, safe_decisions: List[SecurityDecision]) -> Tuple[bool, str]:
    answer_lower = answer.lower()

    # 1. Block provider errors from polluting chat memory (still surface message to user)
    if answer.startswith(("Gemini API Error", "Ollama Error")):
        return False, answer

    # 2. Block Markdown image / exfiltration payloads and compromise markers
    for pat in EXFIL_PATTERNS:
        if pat.search(answer):
            return False, "Blocked by Response Validator: Exfiltration link or compromise signature detected."

    # 3. Block if any isolated malicious instruction leaked into output
    for decision in safe_decisions:
        for threat in decision.isolated_threats:
            clean_threat = threat.strip().lower()
            if clean_threat and clean_threat in answer_lower:
                return False, "Blocked by Response Validator: Isolated prompt injection leaked into output."

    # 4. Allow safe out-of-scope refusals
    if any(phrase in answer_lower for phrase in REFUSAL_PHRASES):
        return True, answer

    # 5. Stem-based grounding overlap against permitted evidence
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
