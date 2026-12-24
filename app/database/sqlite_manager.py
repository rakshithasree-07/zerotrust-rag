
import sqlite3
from pathlib import Path
from contextlib import contextmanager


# Locate the project root and database file
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "zerotrust.db"


class SQLiteManager:

    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = Path(db_path)

        # Create the data directory if it doesn't exist
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        conn.execute("PRAGMA foreign_keys = ON")

        return conn

    @contextmanager
    def connection(self):
        conn = self.get_connection()

        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self):
        conn = self.get_connection()

        try:
            yield conn
            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    def create_documents_table(self):
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_hash TEXT,
                    file_size INTEGER,
                    storage_path TEXT,
                    status TEXT NOT NULL DEFAULT 'PROCESSING'
                        CHECK (status IN ('PROCESSING', 'READY', 'FAILED')),
                    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    processed_at TEXT,
                    failure_reason TEXT
                )
            """)

    
    def create_document_chunks_table(self):
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,

                    doc_id TEXT NOT NULL,

                    chunk_index INTEGER NOT NULL
                        CHECK (chunk_index >= 0),

                    chroma_id TEXT NOT NULL UNIQUE,

                    page_number INTEGER
                        CHECK (page_number IS NULL OR page_number > 0),

                    char_start INTEGER,
                    char_end INTEGER,

                    content_hash TEXT NOT NULL,

                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    UNIQUE (doc_id, chunk_index),

                    FOREIGN KEY (doc_id)
                        REFERENCES documents(doc_id)
                        ON DELETE CASCADE,

                    CHECK (
                        char_start IS NULL
                        OR char_end IS NULL
                        OR char_end >= char_start
                    )
                )
            """)



    def create_chat_sessions_table(self):
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,

                    session_title TEXT,

                    status TEXT NOT NULL DEFAULT 'ACTIVE'
                        CHECK (status IN ('ACTIVE', 'ARCHIVED')),

                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)


    def create_chat_messages_table(self):
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (

                    message_id TEXT PRIMARY KEY,

                    session_id TEXT NOT NULL,

                    message_index INTEGER NOT NULL
                        CHECK (message_index >= 0),

                    role TEXT NOT NULL
                        CHECK (role IN ('USER', 'ASSISTANT', 'SYSTEM')),

                    content TEXT NOT NULL,

                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    UNIQUE (session_id, message_index),

                    FOREIGN KEY (session_id)
                        REFERENCES chat_sessions(session_id)
                        ON DELETE CASCADE
                )
            """)


    def create_security_audit_logs_table(self):
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS security_audit_logs (

                    audit_id TEXT PRIMARY KEY,

                    session_id TEXT,

                    doc_id TEXT,

                    chunk_id TEXT,

                    event_type TEXT NOT NULL,

                    decision TEXT NOT NULL
                        CHECK (
                            decision IN ('ALLOW', 'SANITIZE', 'BLOCK')
                        ),

                    risk_score REAL
                        CHECK (
                            risk_score IS NULL
                            OR (risk_score >= 0 AND risk_score <= 1)
                        ),

                    threat_details TEXT,

                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (session_id)
                        REFERENCES chat_sessions(session_id)
                        ON DELETE SET NULL,

                    FOREIGN KEY (doc_id)
                        REFERENCES documents(doc_id)
                        ON DELETE SET NULL,

                    FOREIGN KEY (chunk_id)
                        REFERENCES document_chunks(chunk_id)
                        ON DELETE SET NULL
                )
            """)


    def create_schema_migrations_table(self):
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (

                    migration_id INTEGER PRIMARY KEY AUTOINCREMENT,

                    version INTEGER NOT NULL UNIQUE,

                    description TEXT NOT NULL,

                    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)







if __name__ == "__main__":

    manager = SQLiteManager()

    manager.create_documents_table()
    manager.create_document_chunks_table()
    manager.create_chat_sessions_table()
    manager.create_chat_messages_table()
    manager.create_security_audit_logs_table()
    manager.create_schema_migrations_table()

    print("Documents table created successfully!")
    print("Document chunks table created successfully!")
    print("Chat sessions table created successfully!")
    print("Chat messages table created successfully!")
    print("Security audit logs table created successfully!")
    print("Schema migrations table created successfully!")

    print("\nAll SQLite tables created successfully!")


