# Candidate Semantic Search

This is a standalone talent-matching engine designed to rank candidates using semantic AI search instead of old-school, word-by-word keyword matching. 

### Why use semantic matching?
Traditional searches fail if a job description asks for a "Machine Learning Engineer" and a candidate's profile only mentions "deep learning" or "PyTorch." This engine solves that. It converts entire candidate profiles and complex job descriptions into 768-dimensional mathematical coordinates (vector embeddings). It then calculates the angle between these vectors (cosine similarity) to find candidates who match the actual **meaning and experience** required for the job, even if they used different words.

### How does the Job Description matching work?
When an HR manager pastes a job description into this system:
1. **It accepts any length**: You can search using a simple phrase (like `"FastAPI Developer"`) or paste a massive, 3-page corporate job posting containing requirements, responsibilities, and company history.
2. **Context over keywords**: The engine doesn't just search for exact terms. It reads the whole description, understands the level of seniority, the tech stack context, and the candidate profile type desired.
3. **Similarity scoring**: It converts the job description into a query vector and compares it directly against your candidate pool in Qdrant, ranking candidates by their match percentage so you see the best matches at the top.

---

## Running System

Here is the search engine ranking candidates by relevance match score:

![Search Engine Running](./1.png)

---

## What Each File Does

Here is a detailed, developer-friendly breakdown of what each file does and how they work together:

* **`db.py`**: This is the central connection hub. Instead of writing connection scripts over and over, this file contains helper functions to talk to your databases. It connects to MongoDB to fetch scraped profiles and initializes the Qdrant client. It is configured to be smart: if you leave `QDRANT_URL` blank in your `.env`, it automatically sets up a local database that saves data directly on your hard drive inside `./qdrant_storage`, meaning you do not need Docker or external servers to run it.
* **`index_profiles.py`**: This is the indexing engine. It connects to MongoDB, reads all candidate profiles, and processes the pre-cleaned `embeddingText` strings. Using your GTX 1660 Ti GPU, it runs the text through the `multi-qa-mpnet-base-dot-v1` transformer model to generate 768-dimensional vector coordinates for each person. Finally, it groups these vectors with metadata (like names, skills, and links) and uploads them to Qdrant.
* **`search.py`**: A CLI command-line playground for testing. It lets you run natural-language search queries directly from your terminal. It converts your search query into an embedding vector, queries the Qdrant database, and prints out a ranked list of candidates complete with a percentage match score (e.g. `71.5% match`).
* **`api.py`**: This is your API gateway. It boots up a FastAPI web server so that frontends, mobile apps, or other scripts can query your matcher. It loads the embedding model into memory once when starting up (making searches extremely fast) and hosts a POST `/search` endpoint where you submit a job description and receive back structured JSON results sorted by relevance.
* **`.env`**: Your configurations file. It holds connection strings, collection names, and API keys. This keeps your credentials secure and separate from the source code.

---

## Setup & Installation

### 1. Set up your virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install PyTorch with CUDA (GPU support)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install remaining packages
```bash
pip install -r requirements.txt
```

### 4. Create your config
Create a `.env` file and set your database connection details. Leave `QDRANT_URL` blank to run Qdrant locally on your disk.

---

## How to Run

### Step 1: Index Candidates
Read your candidates from MongoDB, generate vectors, and save them:
```bash
python index_profiles.py
```

### Step 2: Search via CLI
Test searching with any natural language query:
```bash
python search.py "Senior Python backend developer with FastAPI and Docker"
```

### Step 3: Run the FastAPI Server
Start the API backend for integrations:
```bash
python -m uvicorn api:app --reload
```
* Interactive API Documentation: `http://127.0.0.1:8000/docs`
* POST Search Route: `http://127.0.0.1:8000/search`
