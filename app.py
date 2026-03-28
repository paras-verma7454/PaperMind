import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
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


def get_query_embedding(text):
    result = client_genai.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=VECTOR_SIZE,
        ),
    )
    return result.embeddings[0].values


def search(query, limit=5):
    query_vector = get_query_embedding(query)

    results = qdrant.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=limit,
    )

    return [point.payload["text"] for point in results.points]


def ask_gemini(query, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a helpful assistant. Answer ONLY from the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}
"""

    response = client_genai.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text


def main():
    while True:
        query = input("\nAsk: ")

        if query.lower() in ["exit", "quit"]:
            break

        context_chunks = search(query)
        answer = ask_gemini(query, context_chunks)

        print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()