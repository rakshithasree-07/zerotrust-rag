from pydantic import BaseModel
from typing import List, Optional

class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    source_trust: float = 0.8
    relevance_score: float = 0.0

class SecurityDecision(BaseModel):
    chunk_id: str
    trust_score: float
    risk_level: str          # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    action: str              # "ALLOW", "SANITIZE", "BLOCK"
    clean_text: str
    isolated_threats: List[str] = []
    cross_source_verified: bool = True

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    overall_trust_score: float
    citations: List[str]
    security_logs: List[SecurityDecision]
