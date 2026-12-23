
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingestion.vector_store import (
    collection,
    CHROMA_DB_DIR,
    COLLECTION_NAME
)

DB_PATH = "data/zerotrust.db"

passed = 0
failed = 0
skipped = 0


def check(name, condition):
    global passed, failed

    if condition:
        print(f"{name}: PASS")
        passed += 1
    else:
        print(f"{name}: FAIL")
        failed += 1


def skip(name, reason):
    global skipped
    print(f"{name}: SKIPPED - {reason}")
    skipped += 1


conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA foreign_keys = ON")

try:
    print("=" * 65)
    print("ZEROTRUST MEMBER 1 FINAL INTEGRATION TEST")
    print("=" * 65)

    # 1. DATABASE TABLE VERIFICATION
    print("\n1. SQLITE TABLE VERIFICATION")

    tables = {
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    check("Documents table exists", "documents" in tables)
    check("Document chunks table exists", "document_chunks" in tables)

    if not {"documents", "document_chunks"}.issubset(tables):
        raise RuntimeError("Required SQLite tables are missing.")

    # 2. COLUMN DISCOVERY
    print("\n2. SCHEMA VERIFICATION")

    doc_columns = {
        row[1] for row in conn.execute(
            "PRAGMA table_info(documents)"
        )
    }

    chunk_columns = {
        row[1] for row in conn.execute(
            "PRAGMA table_info(document_chunks)"
        )
    }

    check("Document ID column exists", "doc_id" in doc_columns)
    check("Chunk ID column exists", "chunk_id" in chunk_columns)
    check("Document foreign key exists", "doc_id" in chunk_columns)

    required = {"doc_id", "chunk_id", "chunk_index"}

    if not required.issubset(chunk_columns):
        raise RuntimeError(
            f"Unexpected chunk schema. Available columns: {chunk_columns}"
        )

    # 3. DOCUMENT AND CHUNK RELATIONSHIP
    print("\n3. DOCUMENT-CHUNK RELATIONSHIP")

    documents = conn.execute("""
        SELECT doc_id FROM documents
    """).fetchall()

    chunks = conn.execute("""
        SELECT chunk_id, doc_id, chunk_index
        FROM document_chunks
        ORDER BY doc_id, chunk_index
    """).fetchall()

    check("Document records accessible", isinstance(documents, list))
    check("Chunk records accessible", isinstance(chunks, list))

    document_ids = {row[0] for row in documents}

    orphan_chunks = [
        row for row in chunks
        if row[1] not in document_ids
    ]

    check("No orphan document chunks", len(orphan_chunks) == 0)

    # 4. CHROMADB VERIFICATION
    print("\n4. CHROMADB RECORD VERIFICATION")

    chroma_data = collection.get(include=["metadatas", "documents"])

    chroma_ids = set(chroma_data["ids"])

    check("ChromaDB collection accessible", collection.count() >= 0)
    check("ChromaDB IDs unique", len(chroma_ids) == len(chroma_data["ids"]))

    # 5. SQLITE-CHROMADB ID CONSISTENCY
    print("\n5. SQLITE-CHROMADB CONSISTENCY")

    chroma_id_column = next(
        (name for name in ["chroma_id", "chroma_chunk_id", "vector_id"]
         if name in chunk_columns),
        None
    )

    if chroma_id_column:
        db_chroma_ids = {
            row[0] for row in conn.execute(
                f'SELECT "{chroma_id_column}" '
                'FROM document_chunks'
            ).fetchall()
            if row[0]
        }

        missing_vectors = db_chroma_ids - chroma_ids

        check(
            "SQLite ChromaDB references exist",
            len(missing_vectors) == 0
        )
    else:
        skip(
            "SQLite-ChromaDB ID consistency",
            "No dedicated ChromaDB ID column found"
        )

    # 6. CONTENT HASH VERIFICATION
    print("\n6. CONTENT HASH VERIFICATION")

    hash_column = next(
        (name for name in ["content_hash", "chunk_hash"]
         if name in chunk_columns),
        None
    )

    if hash_column:
        hashes = conn.execute(
            f'SELECT "{hash_column}" FROM document_chunks'
        ).fetchall()

        check(
            "SQLite content hashes accessible",
            all(row[0] for row in hashes)
        )
    else:
        skip("Content hash verification", "Hash column not found")

    # 7. CHROMADB METADATA VERIFICATION
    print("\n7. CHROMADB METADATA VERIFICATION")

    metadatas = chroma_data["metadatas"]

    check(
        "ChromaDB metadata accessible",
        all(metadata is not None for metadata in metadatas)
    )

    check(
        "Source metadata preserved",
        all("source" in metadata for metadata in metadatas)
    )

    check(
        "Chunk index metadata preserved",
        all("chunk_index" in metadata for metadata in metadatas)
    )

    # 8. FINAL DATABASE INTEGRITY
    print("\n8. FINAL DATABASE INTEGRITY")

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    foreign_keys = conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    check("SQLite integrity", integrity == "ok")
    check("Foreign key integrity", len(foreign_keys) == 0)

    print("\nChromaDB location:", CHROMA_DB_DIR)
    print("ChromaDB collection:", COLLECTION_NAME)

finally:
    conn.close()

print("\n" + "=" * 65)
print("MEMBER 1 FINAL INTEGRATION SUMMARY")
print("=" * 65)
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print(f"SKIPPED: {skipped}")
print("=" * 65)
