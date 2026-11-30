"""Read-only assistant HTTP endpoint."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .assistant_service import UnsupportedQuestion, answer_question
from .assistant_workflow import answer_multi_question
from .case_store import CaseNotFoundError

router = APIRouter(prefix="/assistant", tags=["read-only business assistant"])


class QuestionInput(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    use_llm: bool = False
    previous_question: str | None = Field(default=None, max_length=500)


@router.post("/ask")
def ask(payload: QuestionInput):
    try:
        return answer_question(payload.question, use_llm=payload.use_llm)
    except UnsupportedQuestion as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Investigation case not found") from exc
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=503, detail=f"Historical data unavailable: {exc}") from exc


@router.post("/ask/multi")
def ask_multi(payload: QuestionInput):
    """Combine allowlisted read-only sources via LangGraph."""
    try:
        return answer_multi_question(
            payload.question, use_llm=payload.use_llm,
            previous_question=payload.previous_question,
        )
    except UnsupportedQuestion as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Investigation case not found") from exc
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=503, detail=f"Historical data unavailable: {exc}") from exc
