from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from services.graph import create_decision, get_decision
from services.orchestration import decide, get_live_overview, get_recommended_moves_feed

app = FastAPI(title="Context Graph Mobility DSS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"status": "ok", "service": "Context Graph Mobility DSS", "version": "2.0.0"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/live-overview")
async def live_overview():
    try:
        return {"status": "ok", **get_live_overview()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/recommended-moves")
async def recommended_moves(limit: int = 10):
    try:
        return {"status": "ok", **get_recommended_moves_feed(limit=limit)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class DecisionIn(BaseModel):
    id: str
    payload: Dict[str, Any]
    database: Optional[str] = None


@app.post("/decisions")
async def post_decision(dec: DecisionIn):
    try:
        create_decision(dec.id, dec.payload, database=dec.database)
        return {"status": "ok", "id": dec.id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/decisions/{decision_id}")
async def read_decision(decision_id: str, database: Optional[str] = None):
    try:
        node = get_decision(decision_id, database=database)
        if not node:
            raise HTTPException(status_code=404, detail="Decision not found")
        return node
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class DecideRequest(BaseModel):
    request: str
    evidence: Optional[List[str]] = None
    actor: Optional[str] = "mobility_planner_ui"


@app.post("/decide")
async def make_decision(req: DecideRequest):
    try:
        result = decide(request=req.request, evidence=req.evidence, actor_id=req.actor)
        return {"status": "ok", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
