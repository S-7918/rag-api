import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
app = FastAPI(title="RAG Guarded API", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    context: Optional[str] = Field(
        default="Reimbursement policy requires itemized bills within 14 days [handbook.pdf, p.1].",
        max_length=8000,
    )


class AskResponse(BaseModel):
    answer: str
    model: str
    fallback_used: bool = False


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> str:
    expected_key = os.getenv("RAG_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server RAG_API_KEY is not configured",
        )
    if not x_api_key or x_api_key.strip() != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return x_api_key


def generate_answer(question: str, context: str) -> tuple[str, bool]:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key or groq_key.startswith("gsk_your_"):
        return f"Extractive fallback: {context}", True
    try:
        client = Groq(api_key=groq_key)
        resp = client.chat.completions.create(
            model=DEFAULT_MODEL,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "Answer strictly using the provided context. Keep [source, page] citations.",
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
            ],
        )
        content = (resp.choices[0].message.content or "").strip()
        return (content, False) if content else (f"Extractive fallback: {context}", True)
    except Exception:
        return f"Extractive fallback: {context}", True


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, _: str = Depends(verify_api_key)) -> AskResponse:
    answer, fallback_used = generate_answer(payload.question, payload.context or "")
    return AskResponse(answer=answer, model=DEFAULT_MODEL, fallback_used=fallback_used)
