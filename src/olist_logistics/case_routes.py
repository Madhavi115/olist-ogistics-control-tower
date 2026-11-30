"""FastAPI endpoints for human-reviewed investigation cases."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .case_store import (
    CaseNotFoundError,
    InvalidDecisionError,
    case_summary,
    create_priority_cases,
    get_case,
    list_cases,
    review_case,
)

router = APIRouter(prefix="/cases", tags=["investigation cases"])


class ReviewInput(BaseModel):
    decision: str = Field(pattern="^(approved|rejected|needs_information)$")
    reviewer: str = Field(min_length=1, max_length=100)
    notes: str = Field(min_length=1, max_length=2000)


@router.post("/from-investigation", status_code=201)
def from_investigation(payload: "dict"):
    """Run the existing validated investigation and persist its priority cases.

    Do not trust a client-submitted LLM result or arbitrary risk score.
    """
    from pydantic import ValidationError

    from .api import BatchPredictionInput, investigate

    try:
        validated = BatchPredictionInput.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    investigation = investigate(validated).model_dump(mode="json")
    return {"cases": create_priority_cases(investigation)}


@router.get("")
def cases(status: str | None = None):
    try:
        return {"cases": list_cases(status=status)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/summary")
def summary():
    """Counts for dashboard cards; totals cover all stored cases."""
    return case_summary()


@router.get("/{case_id}")
def case_detail(case_id: str):
    try:
        return get_case(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc


@router.post("/{case_id}/review")
def submit_review(case_id: str, review: ReviewInput):
    try:
        return review_case(case_id, review.decision, review.reviewer, review.notes)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc
    except InvalidDecisionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
