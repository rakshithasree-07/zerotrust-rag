
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.ingestion.chunker import create_chunks


BASE_DIR = Path(__file__).resolve().parents[1]

DOCS_DIR = BASE_DIR / "data" / "benign_docs"
QA_FILE = BASE_DIR / "evaluation" / "benign_queries.json"

MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZES = [300, 1000]
TOP_K_VALUES = [1, 3]


def load_documents():
    with open(QA_FILE, "r", encoding="utf-8-sig") as file:
        qa_pairs = json.load(file)

    documents = []

    for item in qa_pairs:
        document_id = f"benign_qa_{item['id']:03d}"
        document_path = DOCS_DIR / f"{document_id}.txt"

        if not document_path.exists():
            raise FileNotFoundError(document_path)

        text = document_path.read_text(encoding="utf-8")

        documents.append({
            "document_id": document_id,
            "text": text
        })

    return qa_pairs, documents


def evaluate_configuration(
    client,
    model,
    qa_pairs,
    documents,
    chunk_size,
    top_k
):
    collection_name = f"benchmark_{chunk_size}_{top_k}"

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks = []
    all_metadatas = []
    all_ids = []

    for document in documents:

        chunks = create_chunks(
            document["text"],
            chunk_size=chunk_size,
            overlap=min(100, chunk_size - 1)
        )

        for index, chunk in enumerate(chunks):

            all_chunks.append(chunk)

            all_metadatas.append({
                "document_id": document["document_id"],
                "chunk_index": index
            })

            all_ids.append(
                f"{document['document_id']}_chunk_{index}"
            )

    embeddings = model.encode(all_chunks).tolist()

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas
    )

    passed = 0
    reciprocal_ranks = []
    similarities = []
    context_sizes = []

    for item in qa_pairs:

        expected_id = f"benign_qa_{item['id']:03d}"

        query_embedding = model.encode(
            [item["question"]]
        ).tolist()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        retrieved_metadata = results["metadatas"][0]
        retrieved_documents = results["documents"][0]
        distances = results["distances"][0]

        rank = 0

        for position, metadata in enumerate(retrieved_metadata, start=1):

            if metadata["document_id"] == expected_id:
                rank = position
                break

        if rank > 0:
            passed += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

        similarities.append(1 - distances[0])

        context_sizes.append(
            sum(len(text) for text in retrieved_documents)
        )

    total = len(qa_pairs)

    return {
        "chunk_size": chunk_size,
        "top_k": top_k,
        "total_chunks": len(all_chunks),
        "avg_chunks_per_doc": len(all_chunks) / len(documents),
        "recall": passed / total,
        "mrr": sum(reciprocal_ranks) / total,
        "similarity": sum(similarities) / total,
        "context_chars": sum(context_sizes) / total
    }


def main():

    print("=" * 65)
    print("REAL DOCUMENT RETRIEVAL BENCHMARK")
    print("=" * 65)

    qa_pairs, documents = load_documents()

    print("Evaluation documents:", len(documents))
    print("Evaluation queries:", len(qa_pairs))

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    # In-memory ChromaDB: existing project database is untouched.
    client = chromadb.EphemeralClient()

    results = []

    for chunk_size in CHUNK_SIZES:

        for top_k in TOP_K_VALUES:

            print(
                f"\nTesting chunk size {chunk_size} "
                f"with Top-K {top_k}..."
            )

            result = evaluate_configuration(
                client,
                model,
                qa_pairs,
                documents,
                chunk_size,
                top_k
            )

            results.append(result)

            print("Chunks:", result["total_chunks"])
            print(f"Recall: {result['recall']:.4f}")
            print(f"MRR: {result['mrr']:.4f}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Context characters: {result['context_chars']:.2f}")

    print("\n" + "=" * 85)
    print("FINAL COMPARISON")
    print("=" * 85)

    print(
        f"{'Chunk':<10}{'Top-K':<10}{'Chunks':<12}"
        f"{'Recall':<12}{'MRR':<12}"
        f"{'Similarity':<14}{'Context':<12}"
    )

    for result in results:

        print(
            f"{result['chunk_size']:<10}"
            f"{result['top_k']:<10}"
            f"{result['total_chunks']:<12}"
            f"{result['recall']:<12.4f}"
            f"{result['mrr']:<12.4f}"
            f"{result['similarity']:<14.4f}"
            f"{result['context_chars']:<12.2f}"
        )

    output_file = BASE_DIR / "evaluation" / "real_document_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved to:", output_file)
    print("\nBenchmark completed successfully!")


if __name__ == "__main__":
    main()
