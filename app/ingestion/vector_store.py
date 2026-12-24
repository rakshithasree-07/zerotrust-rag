
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"

BASE_DIR = Path(__file__).resolve().parents[2]

CHROMA_DB_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "zerotrust_documents"


# Load the embedding model
embedding_model = SentenceTransformer(MODEL_NAME)


# Initialize persistent ChromaDB client
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)


# Create or access the document collection
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of text chunks into numerical embeddings.
    """

    embeddings = embedding_model.encode(texts)

    return embeddings.tolist()


def store_chunks(
    chunks: list[str],
    metadatas: list[dict],
    ids: list[str]
) -> None:
    """
    Generate embeddings and store document chunks in ChromaDB.
    """

    if not chunks:
        return

    if not (len(chunks) == len(metadatas) == len(ids)):
        raise ValueError(
            "Chunks, metadata and IDs must have equal lengths."
        )

    embeddings = generate_embeddings(chunks)

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Successfully stored {len(chunks)} chunks.")


def retrieve_chunks(query: str, top_k: int = 5) -> dict:
    """
    Retrieve the most relevant document chunks for a query.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    return results


def delete_document(source: str) -> None:
    """
    Delete all chunks belonging to a specific document.
    """

    if not source.strip():
        raise ValueError("Document source cannot be empty.")

    collection.delete(
        where={"source": source}
    )

    print(f"Deleted chunks belonging to {source}.")


def get_collection_count() -> int:
    """
    Return the total number of chunks stored in ChromaDB.
    """

    return collection.count()
