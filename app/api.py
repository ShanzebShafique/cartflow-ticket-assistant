from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import ALLOWED_CATEGORIES, TicketRequest, TicketResult
from app.service import (
    BackendUnavailableError,
    InvalidModelOutputError,
    TicketAssistantService,
)

app = FastAPI(
    title="CartFlow Ticket Classification Assistant API",
    version="1.0.0",
    description="Module 5 Student Project: 10-category support triage and grounded summarization.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = TicketAssistantService()


@app.get("/health")
def health_check():
    return {"status": "ok", "mode": service.mode, "categories_count": len(ALLOWED_CATEGORIES)}


@app.get("/categories")
def get_categories():
    return {"categories": list(ALLOWED_CATEGORIES)}


@app.post("/analyze", response_model=TicketResult)
def analyze_ticket(payload: TicketRequest):
    try:
        return service.analyze(payload)
    except InvalidModelOutputError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except BackendUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc