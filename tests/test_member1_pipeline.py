import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import uuid
import chromadb
from pathlib import Path
from pypdf import PdfWriter

from app.ingestion.chunker import split_sentences, create_chunks
from app.ingestion.parser import extract_text
from app.ingestion.vector_store import (
    generate_embeddings,
    store_chunks,
    retrieve_chunks,
    collection,
    chroma_client,
    CHROMA_DB_DIR,
    COLLECTION_NAME
)

passed = 0
failed = 0

def check(name, condition):
    global passed, failed
    if condition:
        print(f"{name}: PASS")
        passed += 1
    else:
        print(f"{name}: FAIL")
        failed += 1


print("=" * 65)
print("ZEROTRUST MEMBER 1 COMBINED PIPELINE TEST")
print("=" * 65)

test_dir = Path("tests")
test_dir.mkdir(exist_ok=True)

txt_path = test_dir / "test_document.txt"
pdf_path = test_dir / "test_document.pdf"

source = "member1_test_" + uuid.uuid4().hex
ids = [source + "_chunk_0", source + "_chunk_1"]

try:
    # 1. CHUNKER TESTS
    print("\n1. CHUNKER TESTING")

    text = (
        "Zero trust security protects documents. "
        "RAG systems retrieve relevant information. "
        "ChromaDB stores vector embeddings. "
        "SQLite stores document metadata."
    )

    sentences = split_sentences(text)
    chunks = create_chunks(text, chunk_size=100, overlap=30)

    check("Sentence splitting", len(sentences) == 4)
    check("Chunk generation", len(chunks) > 0)
    check("Chunk content preservation",
          all(sentence in " ".join(chunks) for sentence in sentences))
    check("Chunk size validation",
          all(len(chunk) <= 100 for chunk in chunks))

    try:
        create_chunks("", 100, 20)
        empty_rejected = False
    except ValueError:
        empty_rejected = True

    check("Empty input rejection", empty_rejected)

    try:
        create_chunks(text, 100, 100)
        overlap_rejected = False
    except ValueError:
        overlap_rejected = True

    check("Invalid overlap rejection", overlap_rejected)

    # 2. PARSER TESTS
    print("\n2. DOCUMENT PARSER TESTING")

    txt_content = (
        "ZeroTrust RAG chatbot protects retrieved documents. "
        "Document provenance improves security."
    )

    txt_path.write_text(txt_content, encoding="utf-8")

    extracted_txt = extract_text(str(txt_path))

    check("TXT extraction", extracted_txt == txt_content)

    # Create a PDF fixture with selectable text.
    # pypdf itself cannot generate text content, so use an
    # existing sample PDF at tests/sample.pdf if available.
    sample_pdf = test_dir / "sample.pdf"

    if sample_pdf.exists():
        extracted_pdf = extract_text(str(sample_pdf))
        check("PDF extraction", bool(extracted_pdf.strip()))
    else:
        print("PDF extraction: SKIPPED - add tests/sample.pdf")

    try:
        extract_text(str(test_dir / "missing.txt"))
        missing_rejected = False
    except FileNotFoundError:
        missing_rejected = True

    check("Missing file rejection", missing_rejected)

    # 3. EMBEDDING TEST
    print("\n3. EMBEDDING GENERATION")

    test_chunks = [
        "Zero trust security checks retrieved documents.",
        "ChromaDB stores document embeddings for retrieval."
    ]

    embeddings = generate_embeddings(test_chunks)

    check("Embedding generation", len(embeddings) == 2)
    check("Embedding dimensions",
          len(embeddings[0]) > 0 and
          len(embeddings[0]) == len(embeddings[1]))

    # 4. CHROMADB STORAGE
    print("\n4. CHROMADB PERSISTENCE")

    metadata = [
        {"source": source, "chunk_index": 0, "content_hash": "hash_0"},
        {"source": source, "chunk_index": 1, "content_hash": "hash_1"}
    ]

    store_chunks(test_chunks, metadata, ids)

    stored = collection.get(ids=ids)

    check("Vector insertion", len(stored["ids"]) == 2)
    check("Chunk ID preservation", set(stored["ids"]) == set(ids))
    check("Metadata preservation",
          len(stored["metadatas"]) == 2 and
          stored["metadatas"][0]["source"] == source or
          stored["metadatas"][1]["source"] == source)

    check("Content preservation",
          set(stored["documents"]) == set(test_chunks))

    # 5. VECTOR RETRIEVAL
    print("\n5. VECTOR RETRIEVAL")

    results = retrieve_chunks(
        "Zero trust security checks retrieved documents",
        top_k=1
    )

    check("Query retrieval",
          len(results["ids"]) > 0 and len(results["ids"][0]) > 0)

    # 6. REOPEN PERSISTENT DATABASE
    print("\n6. CHROMADB RESTART VERIFICATION")

    new_client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )

    reopened = new_client.get_collection(COLLECTION_NAME)
    reopened_data = reopened.get(ids=ids)

    check("Persistence after reopening",
          set(reopened_data["ids"]) == set(ids))

    # 7. CLEANUP
    print("\n7. TEST CLEANUP")

    collection.delete(ids=ids)

    remaining = collection.get(ids=ids)

    check("Temporary vectors deleted",
          len(remaining["ids"]) == 0)

finally:
    collection.delete(ids=ids)

    if txt_path.exists():
        txt_path.unlink()

    if pdf_path.exists():
        pdf_path.unlink()

    print("\nTemporary test data cleaned up.")

print("\n" + "=" * 65)
print("MEMBER 1 PIPELINE TEST SUMMARY")
print("=" * 65)
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 65)
