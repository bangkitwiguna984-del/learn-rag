import hashlib
import re
import sqlite3
import numpy as np
from config import DB_PATH
from chunking import load_documents, chunk_document, STOPWORDS
from embeddings import embed


# Schema
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    chunk_index INTEGER NOT NULL,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
    );

-- Full-text index over chunks.txt
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='porter unicode61'
    );

-- Triggers: keep the full-text index in sync with the chunks table automatically
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""

# Converting vectors to bytes and cosine for SQL


def to_blob(vec):
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob):
    return np.frombuffer(blob, dtype=np.float32)


def cosine_sim(a_blob, b_blob):
    a, b = from_blob(a_blob), from_blob(b_blob)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Connecting


def connect(path=DB_PATH):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.create_function("cosine_sim", 2, cosine_sim, deterministic=True)
    conn.executescript(SCHEMA)
    return conn

# Ingestion (indexing the RAG)


def ingest(conn):
    docs = load_documents()
    for doc in docs:
        content_hash = hashlib.sha256(doc["text"].encode()).hexdigest()
        row = conn.execute("SELECT id, content_hash FROM documents WHERE source = ?",
                           (doc["source"],)).fetchone()

        if row and row["content_hash"] == content_hash:
            print(f"unchanged: {doc['source']}")
            continue

        if row:
            conn.execute(
                "DELETE FROM chunks WHERE document_id = ?", (row["id"],))
            conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))

        chunks = chunk_document(doc)
        vectors = embed([c["text"] for c in chunks])

        doc_id = conn.execute(
            "INSERT INTO documents (source, title, content_hash) VALUES (?, ?, ?)",
            (doc["source"], doc["title"], content_hash)).lastrowid
        conn.executemany(
            "INSERT INTO chunks (document_id, chunk_index, section, text, embedding) "
            "VALUES (?, ?, ?, ?, ?)",
            [(doc_id, c["index"], c["section"], c["text"], to_blob(v))
             for c, v in zip(chunks, vectors)])
        print(f" ingested: {doc["source"]} ({len(chunks)} chunks)")

    # Remove documents whose files were deleted from data/
    current = [d["source"] for d in docs]
    placeholders = ",".join("?" * len(current))
    stale = conn.execute(f"SELECT id, source FROM documents WHERE source NOT IN ({placeholders})",
                         current).fetchall()
    for row in stale:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (row["id"],))
        conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))
        print(f"  removed:   {row['source']}")

    conn.commit()

# Vector search


def vector_search(conn, query, k=5, qvec=None):
    if qvec is None:
        qvec = embed([query])[0]
    rows = conn.execute("""
        SELECT c.id, d.source, c.section, c.text,
               cosine_sim(c.embedding, :qvec) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY score DESC
        LIMIT :k
    """, {"qvec": to_blob(qvec), "k": k}).fetchall()
    return [dict(r) for r in rows]

# Keyword search


def fts_query(text):
    """'How long is the cold brew?' → '"long" OR "cold" OR "brew"'"""
    words = [w for w in re.findall(
        r"\w+", text.lower()) if w not in STOPWORDS and len(w) > 1]
    return " OR ".join(f'"{w}"' for w in words)


def keyword_search(conn, query, k=5):
    q = fts_query(query)
    if not q:
        return []
    rows = conn.execute("""
        SELECT c.id, d.source, c.section, c.text,
               bm25(chunks_fts) AS score           -- lower (more negative) = better match
        FROM chunks_fts
        JOIN chunks c    ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH :q
        ORDER BY score
        LIMIT :k
    """, {"q": q, "k": k}).fetchall()
    return [dict(r) for r in rows]


# Hybrid search
HYBRID_SQL = """
WITH vec AS (                       -- top-n by meaning, ranked 1..n
    SELECT id, ROW_NUMBER() OVER (ORDER BY score DESC) AS rnk
    FROM (SELECT id, cosine_sim(embedding, :qvec) AS score
          FROM chunks ORDER BY score DESC LIMIT :n)
),
kw AS (                             -- top-n by keywords, ranked 1..n
    SELECT id, ROW_NUMBER() OVER (ORDER BY score) AS rnk
    FROM (SELECT rowid AS id, bm25(chunks_fts) AS score
          FROM chunks_fts WHERE chunks_fts MATCH :qfts
          ORDER BY score LIMIT :n)
),
fused AS (                          -- Reciprocal Rank Fusion
    SELECT id, SUM(1.0 / (:rrf_k + rnk)) AS score
    FROM (SELECT id, rnk FROM vec UNION ALL SELECT id, rnk FROM kw)
    GROUP BY id
)
SELECT c.id, d.source, c.section, c.text, f.score
FROM fused f
JOIN chunks c    ON c.id = f.id
JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC
LIMIT :k
"""


def hybrid_search(conn, query, k=5, qvec=None, n=20, rrf_k=60):
    if qvec is None:
        qvec = embed([query])[0]
    qfts = fts_query(query)
    if not qfts:                                # question was only stopwords
        return vector_search(conn, query, k, qvec)
    rows = conn.execute(HYBRID_SQL, {"qvec": to_blob(qvec), "qfts": qfts,
                                     "n": n, "rrf_k": rrf_k, "k": k}).fetchall()
    return [dict(r) for r in rows]


# Demo
if __name__ == "__main__":
    conn = connect()
    print("Ingesting:")
    ingest(conn)

    print("\nWhat's in the database:")
    for r in conn.execute("""
        SELECT d.source,
               COUNT(*)                 AS n_chunks,
               SUM(LENGTH(c.text))      AS chars,
               SUM(LENGTH(c.embedding)) AS vector_bytes
        FROM documents d JOIN chunks c ON c.document_id = d.id
        GROUP BY d.source
    """):
        print("  ", dict(r))

    for q in ["What should I do if my computer gets stolen?",
              "Rp 150.000 meal allowance"]:
        print(f"\nQ: {q}")
        for name, fn in [("keyword", keyword_search),
                         ("vector", vector_search),
                         ("hybrid", hybrid_search)]:
            top = fn(conn, q, k=3)
            print(f"  {name:<8}", [
                  f"{r['source']}>{r['section']}" for r in top])
