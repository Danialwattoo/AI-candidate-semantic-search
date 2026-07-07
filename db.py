import os
from pathlib import Path
from pymongo import MongoClient
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()


def get_mongo_collection():
    client = MongoClient(os.getenv("MONGO_URI"))
    db = client[os.getenv("MONGO_DB_NAME", "linkedin_leads")]
    collection = db[os.getenv("MONGO_COLLECTION_NAME", "normalized_profiles")]
    return client, collection


def get_qdrant_client():
    qdrant_url = os.getenv("QDRANT_URL")

    if qdrant_url:
        # Remote Qdrant server or Qdrant Cloud
        # Set a 60-second timeout to handle high-latency or slow connections safely
        return QdrantClient(
            url=qdrant_url,
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=60.0
        )

    # Default: local disk storage — no Docker, no server needed
    # Data is persisted in the qdrant_storage/ folder next to this file
    storage_path = Path(__file__).parent / "qdrant_storage"
    storage_path.mkdir(exist_ok=True)
    return QdrantClient(path=str(storage_path))

