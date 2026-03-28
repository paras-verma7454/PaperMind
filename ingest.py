import os
import uuid
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load env
load_dotenv()

# Gemini client
client_genai = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Qdrant client
qdrant = QdrantClient("http://localhost:6333")

COLLECTION = "docs"
VECTOR_SIZE = 768


def create_collection():
    if not qdrant.collection_exists(COLLECTION):
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks


def get_doc_embedding(text):
    result = client_genai.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=VECTOR_SIZE,
        ),
    )
    return result.embeddings[0].values


def ingest_pdf(file_path):
    try:
        reader = PdfReader(file_path)

        full_text = ""
        for page in reader.pages:
            full_text += page.extract_text() or ""

        chunks = chunk_text(full_text)

        points = []
        for chunk in chunks:
            embedding = get_doc_embedding(chunk)

            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={"text": chunk},
                )
            )

        qdrant.upsert(collection_name=COLLECTION, points=points)
    except Exception as e:
        print(f"Error ingesting PDF: {e}")
        raise


if __name__ == "__main__":
    create_collection()
    ingest_pdf("sample.pdf")
    print("✅ Ingestion complete")
