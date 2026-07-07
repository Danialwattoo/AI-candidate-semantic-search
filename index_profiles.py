"""
index_profiles.py

Reads normalized candidate profiles from MongoDB, generates semantic
embeddings using a lightweight local transformer model, and indexes
them into Qdrant for fast vector similarity search.

Run this once initially, and again whenever new candidates are ingested.
"""
import os
import sys
import torch
from dotenv import load_dotenv
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from db import get_mongo_collection, get_qdrant_client

load_dotenv()

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "candidates")

# multi-qa-mpnet-base-dot-v1 is trained specifically for query-to-document matching
# 768 dimensions gives much better accuracy for HR candidate ranking
EMBEDDING_MODEL = "multi-qa-mpnet-base-dot-v1"
VECTOR_SIZE = 768


def main():
    # Automatically detect if CUDA is available, otherwise fallback to CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedding model on {device.upper()}...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    print("Connecting to MongoDB...")
    mongo_client, collection = get_mongo_collection()
    candidates = list(collection.find({}, {"_id": 0}))
    mongo_client.close()

    if not candidates:
        print("No candidates found. Run the ingestion pipeline in PFProjects first.")
        sys.exit(1)

    print(f"Found {len(candidates)} candidates.")

    print("Connecting to Qdrant...")
    qdrant = get_qdrant_client()

    # Create the collection if it doesn't exist yet
    if not qdrant.collection_exists(COLLECTION_NAME):
        print(f"Creating Qdrant collection '{COLLECTION_NAME}'...")
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
        )

    print("Generating embeddings and indexing candidates...")
    points = []

    for idx, candidate in enumerate(candidates):
        embedding_text = candidate.get("embeddingText")
        if not embedding_text:
            print(f"Skipping {candidate.get('name', 'unknown')} — no embeddingText found.")
            continue

        vector = model.encode(embedding_text).tolist()

        # Only store lightweight metadata in Qdrant payload
        # Full profile is always available in MongoDB via the 'id' key
        payload = {
            "id": candidate.get("id"),
            "name": candidate.get("name"),
            "title": candidate.get("title"),
            "location": candidate.get("location"),
            "skills": candidate.get("skills", []),
            "profileUrl": candidate.get("profileUrl"),
        }

        points.append(PointStruct(id=idx, vector=vector, payload=payload))

    qdrant.upsert(collection_name=COLLECTION_NAME, wait=True, points=points)

    total = qdrant.count(COLLECTION_NAME).count
    print(f"\nIndexing complete! {len(points)} vectors uploaded.")
    print(f"Total vectors in Qdrant collection '{COLLECTION_NAME}': {total}")


if __name__ == "__main__":
    main()
