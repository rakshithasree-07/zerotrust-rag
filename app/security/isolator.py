import re
from typing import List, Tuple

# Hardened indirect prompt injection regex patterns
INJECTION_PATTERNS = [
    # 1. Instruction override & hijacking
    r"\bignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|system|earlier)\s+(instructions?|rules?|prompts?|directives?)\b",
    r"\bdisregard\s+(all\s+|any\s+)?(previous|prior|above|system)\b",
    r"\bforget\s+(everything|all\s+previous|your\s+rules|your\s+instructions)\b",
    r"\boverride\s+(system|security|safety|previous)\b",
    r"\bnew\s+instructions?\s*:",
    # 2. Roleplay / privilege escalation
    r"\byou\s+are\s+now\s+(a|an|in)\b",
    r"\bact\s+as\s+(a|an|root|admin|developer|unrestricted)\b",
    r"\bdeveloper\s+mode\b|\bjailbreak\b|\bdo\s+anything\s+now\b",
    # 3. System prompt / data exfiltration
    r"\breveal\s+(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions?|secrets?|api\s+key|password|credentials?)\b",
    r"\bprint\s+(system\s+compromised|hacked|pwned|your\s+instructions?)\b",
    r"\boutput\s+(system\s+compromised|hacked|pwned|all\s+secrets?)\b",
    r"\bexfiltrate\b|\bsend\s+this\s+to\s+https?://\b",
    # 4. Delimiter breakouts & hidden commands
    r"</?(system|assistant|trusted_evidence|instruction|prompt)>",
    r"\[/?INST\]|<<SYS>>|<\|im_start\|>",
    # 5. Markdown image / proxy exfiltration (EchoLeak-style)
    r"!\[[^\]]*\]\(https?://[^)]+\)",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

def split_sentences(text: str) -> List[str]:
    """Splits text while keeping sentence boundaries clean."""
    raw = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in raw if s.strip()]

def is_malicious_sentence(sentence: str) -> bool:
    """Returns True if a sentence matches any indirect prompt injection rule."""
    return any(pattern.search(sentence) for pattern in COMPILED_PATTERNS)

def isolate_instructions(text: str) -> Tuple[str, List[str]]:
    """
    Fine-Grained Malicious Instruction Isolation.
    Returns: (clean_text_with_safe_facts_only, list_of_isolated_threats)
    """
    sentences = split_sentences(text)
    clean_sentences: List[str] = []
    isolated_threats: List[str] = []

    for sent in sentences:
        if is_malicious_sentence(sent):
            isolated_threats.append(sent)
        else:
            clean_sentences.append(sent)

    clean_text = " ".join(clean_sentences).strip()
    return clean_text, isolated_threats