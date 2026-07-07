"""
api.py

FastAPI server that exposes semantic candidate search via HTTP.
The frontend or any client can POST a job description and get
back a ranked list of candidates with their match scores.

Run it with:
    uvicorn api:app --reload
"""
import os
import torch
from typing import List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from db import get_qdrant_client, get_mongo_collection

load_dotenv()

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "candidates")
EMBEDDING_MODEL = "multi-qa-mpnet-base-dot-v1"

app = FastAPI(
    title="Candidate Semantic Search API",
    description="Rank candidates against an HR job description using vector similarity.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup — not on every request
# Automatically detects if CUDA is compiled and available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(EMBEDDING_MODEL, device=device)


# Request / Response Schemas
class SearchRequest(BaseModel):
    job_description: str = Field(..., example="Python developer with FastAPI and Docker experience")
    top_k: int = Field(default=5, ge=1, le=20)

class CandidateResult(BaseModel):
    rank: int
    match_score: float
    match_percentage: float
    name: Optional[str] = None
    title: Optional[str] = None
    location: Optional[str] = None
    skills: List[str] = []
    profileUrl: Optional[str] = None
    mongo_id: Optional[str] = None

class SearchResponse(BaseModel):
    job_description: str
    total_results: int
    candidates: List[CandidateResult]


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Candidate Semantic Search",
        "qdrant": os.getenv("QDRANT_URL"),
        "model": EMBEDDING_MODEL
    }


@app.post("/search", response_model=SearchResponse)
def semantic_search(req: SearchRequest):
    """
    Rank candidates based on semantic similarity to the provided HR job description.
    Returns top candidates with their relevance scores.
    """
    qdrant = get_qdrant_client()

    if not qdrant.collection_exists(COLLECTION_NAME):
        raise HTTPException(
            status_code=503,
            detail="Qdrant collection not found. Run 'python index_profiles.py' first."
        )

    # Embed the HR job description
    query_vector = model.encode(req.job_description).tolist()

    # Run cosine similarity search
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=req.top_k,
        score_threshold=0.1
    )

    candidates = []
    for rank, hit in enumerate(response.points, start=1):
        p = hit.payload
        candidates.append(CandidateResult(
            rank=rank,
            match_score=round(hit.score, 4),
            match_percentage=round(hit.score * 100, 1),
            name=p.get("name"),
            title=p.get("title"),
            location=p.get("location"),
            skills=p.get("skills", []),
            profileUrl=p.get("profileUrl"),
            mongo_id=p.get("id")
        ))

    return SearchResponse(
        job_description=req.job_description,
        total_results=len(candidates),
        candidates=candidates
    )


@app.get("/stats")
def collection_stats():
    """
    Returns the number of indexed candidates in Qdrant
    and the total records in MongoDB.
    """
    qdrant = get_qdrant_client()
    mongo_client, mongo_collection = get_mongo_collection()

    qdrant_count = qdrant.count(COLLECTION_NAME).count if qdrant.collection_exists(COLLECTION_NAME) else 0
    mongo_count = mongo_collection.count_documents({})
    mongo_client.close()

    return {
        "qdrant_indexed_candidates": qdrant_count,
        "mongo_total_candidates": mongo_count,
        "collection": COLLECTION_NAME
    }
