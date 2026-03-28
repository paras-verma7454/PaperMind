# RAG with Gemini + Qdrant (PDF Chat)

A small Retrieval-Augmented Generation (RAG) project that:

1. Extracts text from a PDF
2. Chunks and embeds it with Gemini embeddings
3. Stores vectors in Qdrant
4. Answers questions using retrieved context + Gemini generation

## Stack

- Python 3.13+ (managed with `uv`)
- `google-genai` (embeddings + generation)
- Qdrant (vector database, via Docker)
- `pypdf` (PDF extraction)

## Project Files

- `ingest.py`: Creates/recreates a Qdrant collection and ingests `sample.pdf`
- `app.py`: CLI chat loop for retrieval + answer generation
- `docker-compose.yml`: Runs Qdrant on `localhost:6333`

## Prerequisites

- Docker Desktop (or Docker Engine)
- `uv` installed
- Gemini API key

## Setup

1. Install dependencies with `uv`:

```powershell
uv sync
```

2. Add environment variables in `.env`:

```env
GEMINI_API_KEY=your_api_key_here
```

3. Start Qdrant:

```powershell
docker compose up -d
```

## Run

1. Ingest the PDF into Qdrant:

```powershell
uv run python ingest.py
```

2. Start the query app:

```powershell
uv run python app.py
```

3. Ask questions in the terminal. Type `exit` or `quit` to stop.

## Important Notes

- `ingest.py` currently ingests only `sample.pdf` (hardcoded in `__main__`).
- `ingest.py` now creates the `docs` collection only if it does not exist.
- Answers are constrained by prompt instructions to use retrieved context only.

## How It Works

### Big Picture

```
PDF -> chunk -> embed -> store (Qdrant)

User query -> embed -> search -> context -> Gemini -> answer
```

1. `ingest.py`
- Reads PDF text using `PdfReader`
- Splits text into overlapping character chunks
- Creates document embeddings (`RETRIEVAL_DOCUMENT`)
- Upserts chunks as points in Qdrant

2. `app.py`
- Embeds user query (`RETRIEVAL_QUERY`)
- Searches top matching chunks in Qdrant
- Builds a context prompt and sends it to `gemini-2.5-flash`
- Prints the answer

## Troubleshooting

- `Connection refused` for Qdrant:
  - Ensure Docker is running and `docker compose up -d` completed.
- Empty/poor answers:
  - Re-run ingestion and verify your PDF has extractable text (not scanned image-only pages).
- Auth errors from Gemini:
  - Check `.env` contains a valid `GEMINI_API_KEY`.
