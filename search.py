"""
search.py

Accepts an HR job description query, converts it into a semantic
embedding vector, queries Qdrant using cosine similarity, and
displays the top matching candidates ranked by relevance score.

Usage:
    python search.py "Looking for a Python backend engineer with FastAPI and Docker experience"
    python search.py  # runs a built-in demo query
"""
import sys
import os
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from db import get_qdrant_client

load_dotenv()

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "candidates")
EMBEDDING_MODEL = "multi-qa-mpnet-base-dot-v1"


def search(job_description: str, top_k: int = 5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    query_vector = model.encode(job_description).tolist()

    qdrant = get_qdrant_client()

    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        score_threshold=0.1  # ignore very poor matches
    )

    return response.points


def display_results(job_description: str, results):
    print("\n" + "=" * 60)
    print(f" Job Description: {job_description}")
    print(f" Top {len(results)} Candidates (Ranked by Relevance)")
    print("=" * 60)

    if not results:
        print("\nNo matching candidates found. Try a broader query.")
        return

    for rank, hit in enumerate(results, start=1):
        p = hit.payload
        score_pct = round(hit.score * 100, 1)

        print(f"\n  #{rank}  {p.get('name', 'Unknown')}  [{score_pct}% match]")
        print(f"  Title    : {p.get('title', 'N/A')}")
        print(f"  Location : {p.get('location', 'N/A')}")

        skills = p.get("skills", [])
        top_skills = ", ".join(skills[:8]) + (" ..." if len(skills) > 8 else "")
        print(f"  Skills   : {top_skills or 'N/A'}")
        print(f"  Profile  : {p.get('profileUrl', 'N/A')}")
        print(f"  {'-' * 56}")

    print()


def main():
    # Accept a query from command line args or fall back to a demo
    if len(sys.argv) > 1:
        job_description = " ".join(sys.argv[1:])
    else:
        job_description = "Senior Python backend developer with FastAPI and Docker experience in Lahore"

    results = search(job_description, top_k=5)
    display_results(job_description, results)


if __name__ == "__main__":
    main()
