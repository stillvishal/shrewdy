from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlite_vec

from .clock import Clock, local_now, utc_text
from .storage import Database

EMBEDDING_DIM = 384
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 5

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


class RAGError(ValueError):
    """Raised when RAG input or storage is invalid."""


def _tokenize(text: str) -> list[str]:
    tokens = _WORD_RE.findall(text.lower())
    meaningful = [token for token in tokens if token not in _STOPWORDS]
    return meaningful or tokens


def embed_text(text: str, *, dimensions: int = EMBEDDING_DIM) -> list[float]:
    """Create a deterministic, dependency-free hashed bag-of-words embedding."""
    if not isinstance(text, str):
        raise RAGError("Text to embed must be a string.")
    vector = [0.0] * dimensions
    counts = Counter(_tokenize(text))
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % dimensions
        sign = 1.0 if (value >> 32) & 1 else -1.0
        vector[index] += sign * (1.0 + math.log(count))

    norm_squared = sum(component * component for component in vector)
    if norm_squared == 0.0:
        return vector
    norm = math.sqrt(norm_squared)
    return [component / norm for component in vector]


def _normalize_chunk_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character-bounded chunks on word boundaries."""
    if not isinstance(text, str):
        raise RAGError("Text to chunk must be a string.")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise RAGError("chunk_size must be a positive integer.")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0:
        raise RAGError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise RAGError("overlap must be smaller than chunk_size.")

    normalized = _normalize_chunk_text(text)
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    words = normalized.split(" ")
    chunks: list[str] = []
    current_words: list[str] = []
    current_length = 0

    def flush_with_overlap() -> None:
        nonlocal current_words, current_length
        if not current_words:
            return
        chunks.append(" ".join(current_words))
        overlap_words: list[str] = []
        overlap_length = 0
        for previous in reversed(current_words):
            extra = len(previous) if not overlap_words else len(previous) + 1
            if overlap_length + extra > overlap:
                break
            overlap_words.insert(0, previous)
            overlap_length += extra
        current_words = overlap_words
        current_length = overlap_length

    for word in words:
        if len(word) > chunk_size:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []
                current_length = 0
            for offset in range(0, len(word), chunk_size):
                chunks.append(word[offset : offset + chunk_size])
            continue

        added = len(word) if not current_words else len(word) + 1
        if current_words and current_length + added > chunk_size:
            flush_with_overlap()
            added = len(word) if not current_words else len(word) + 1
            if current_length + added > chunk_size:
                # A large overlap left too little room; start a fresh chunk.
                current_words = []
                current_length = 0
                added = len(word)
        current_words.append(word)
        current_length += added

    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


@dataclass(frozen=True)
class _ChunkRow:
    chunk_id: int
    document_id: int
    source: str
    kind: str
    title: str | None
    chunk_index: int
    content: str


class RAGStore:
    """Local sqlite-vec backed store for PDF chunks and chat summaries."""

    def __init__(
        self,
        db: Database | str | Path,
        *,
        clock: Clock = local_now,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if isinstance(db, Database):
            database = db
        elif isinstance(db, (str, Path)):
            database = Database(db)
        else:
            raise RAGError("RAGStore requires a shrewdy Database instance or DB path.")
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise RAGError("chunk_size must be a positive integer.")
        if (
            not isinstance(chunk_overlap, int)
            or isinstance(chunk_overlap, bool)
            or chunk_overlap < 0
            or chunk_overlap >= chunk_size
        ):
            raise RAGError("chunk_overlap must be non-negative and smaller than chunk_size.")
        self._db = database
        self._clock = clock
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._db.initialize()
        self._initialize_schema()

    @property
    def db_path(self) -> str:
        return str(self._db.path)

    @contextmanager
    def _vec_connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self._db.path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.enable_load_extension(True)
        try:
            sqlite_vec.load(connection)
        finally:
            connection.enable_load_extension(False)
        try:
            yield connection
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._vec_connection() as connection:
            connection.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS rag_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL DEFAULT 'document',
                    title TEXT,
                    metadata TEXT NOT NULL DEFAULT '{{}}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL
                        REFERENCES rag_documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rag_chunks_document
                    ON rag_chunks(document_id, chunk_index);

                CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunk_vectors USING vec0(
                    embedding float[{EMBEDDING_DIM}] distance_metric=cosine
                );
                """
            )
            connection.commit()

    @staticmethod
    def _validate_text(value: object, label: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise RAGError(f"{label} must be a non-empty string.")
        return value

    @staticmethod
    def _validate_source(source: object) -> str:
        if not isinstance(source, str) or not source.strip():
            raise RAGError("source must be a non-empty string.")
        return source.strip()

    def _replace_document(
        self,
        *,
        source: str,
        text: str,
        kind: str,
        title: str | None,
        metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        chunks = chunk_text(
            text, chunk_size=self._chunk_size, overlap=self._chunk_overlap
        )
        if not chunks:
            raise RAGError("No indexable text was provided.")
        created_at = utc_text(self._clock())
        metadata_json = json.dumps(
            dict(metadata or {}), ensure_ascii=False, sort_keys=True
        )

        with self._vec_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                existing = connection.execute(
                    "SELECT id FROM rag_documents WHERE source = ?", (source,)
                ).fetchone()
                if existing is not None:
                    old_id = int(existing["id"])
                    old_chunk_ids = [
                        int(row["id"])
                        for row in connection.execute(
                            "SELECT id FROM rag_chunks WHERE document_id = ?",
                            (old_id,),
                        ).fetchall()
                    ]
                    for chunk_id in old_chunk_ids:
                        connection.execute(
                            "DELETE FROM rag_chunk_vectors WHERE rowid = ?",
                            (chunk_id,),
                        )
                    connection.execute(
                        "DELETE FROM rag_documents WHERE id = ?", (old_id,)
                    )

                cursor = connection.execute(
                    """
                    INSERT INTO rag_documents
                        (source, kind, title, metadata, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (source, kind, title, metadata_json, created_at),
                )
                document_id = int(cursor.lastrowid)
                chunk_ids: list[int] = []
                for chunk_index, content in enumerate(chunks):
                    chunk_cursor = connection.execute(
                        """
                        INSERT INTO rag_chunks
                            (document_id, chunk_index, content)
                        VALUES (?, ?, ?)
                        """,
                        (document_id, chunk_index, content),
                    )
                    chunk_id = int(chunk_cursor.lastrowid)
                    chunk_ids.append(chunk_id)
                    embedding = embed_text(content)
                    connection.execute(
                        "INSERT INTO rag_chunk_vectors (rowid, embedding) VALUES (?, ?)",
                        (chunk_id, sqlite_vec.serialize_float32(embedding)),
                    )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

        return {
            "status": "indexed",
            "document_id": document_id,
            "source": source,
            "kind": kind,
            "title": title,
            "chunks": len(chunk_ids),
        }

    def index_document(
        self,
        source: str,
        text: str,
        *,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized_source = self._validate_source(source)
        normalized_text = self._validate_text(text, "Document text")
        if title is not None:
            if not isinstance(title, str):
                raise RAGError("title must be a string or None.")
            title = title.strip() or None
        if metadata is not None and not isinstance(metadata, Mapping):
            raise RAGError("metadata must be a mapping or None.")
        return self._replace_document(
            source=normalized_source,
            text=normalized_text,
            kind="document",
            title=title,
            metadata=metadata,
        )

    def index_summary(
        self,
        summary: str,
        *,
        source: str = "chat-summary",
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized_source = self._validate_source(source)
        normalized_summary = self._validate_text(summary, "Summary")
        if title is not None:
            if not isinstance(title, str):
                raise RAGError("title must be a string or None.")
            title = title.strip() or None
        if metadata is not None and not isinstance(metadata, Mapping):
            raise RAGError("metadata must be a mapping or None.")
        return self._replace_document(
            source=normalized_source,
            text=normalized_summary,
            kind="summary",
            title=title,
            metadata=metadata,
        )

    def index_chat_summary(
        self,
        summary: str,
        *,
        source: str = "chat-summary",
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.index_summary(
            summary, source=source, title=title, metadata=metadata
        )

    def retrieve(self, query: str, *, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise RAGError("query must be a non-empty string.")
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise RAGError("top_k must be a positive integer.")
        if not _tokenize(query):
            return []

        query_vector = embed_text(query)
        with self._vec_connection() as connection:
            vector_rows = connection.execute(
                """
                SELECT rowid, distance
                FROM rag_chunk_vectors
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (sqlite_vec.serialize_float32(query_vector), top_k),
            ).fetchall()
            if not vector_rows:
                return []
            chunk_ids = [int(row["rowid"]) for row in vector_rows]
            placeholders = ",".join("?" for _ in chunk_ids)
            chunk_rows = connection.execute(
                f"""
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    c.chunk_index,
                    c.content,
                    d.source,
                    d.kind,
                    d.title
                FROM rag_chunks c
                JOIN rag_documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()

        by_id: dict[int, _ChunkRow] = {}
        for row in chunk_rows:
            by_id[int(row["chunk_id"])] = _ChunkRow(
                chunk_id=int(row["chunk_id"]),
                document_id=int(row["document_id"]),
                source=row["source"],
                kind=row["kind"],
                title=row["title"],
                chunk_index=int(row["chunk_index"]),
                content=row["content"],
            )

        results: list[dict[str, Any]] = []
        for row in vector_rows:
            chunk = by_id.get(int(row["rowid"]))
            if chunk is None:
                continue
            distance = float(row["distance"])
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source,
                    "kind": chunk.kind,
                    "title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "distance": distance,
                    "score": 1.0 - distance,
                }
            )
        return results


# Friendly aliases and module-level helpers for indexing/retrieval.
LocalRAG = RAGStore


def _coerce_store(store_or_db: RAGStore | Database | str | Path) -> RAGStore:
    if isinstance(store_or_db, RAGStore):
        return store_or_db
    return RAGStore(store_or_db)


def index_document(
    store_or_db: RAGStore | Database | str | Path,
    source: str,
    text: str,
    *,
    title: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _coerce_store(store_or_db).index_document(
        source, text, title=title, metadata=metadata
    )


def index_summary(
    store_or_db: RAGStore | Database | str | Path,
    summary: str,
    *,
    source: str = "chat-summary",
    title: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _coerce_store(store_or_db).index_summary(
        summary, source=source, title=title, metadata=metadata
    )


def retrieve(
    store_or_db: RAGStore | Database | str | Path,
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    return _coerce_store(store_or_db).retrieve(query, top_k=top_k)
