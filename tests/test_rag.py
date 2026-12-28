import pytest

from shrewdy.rag import EMBEDDING_DIM, RAGError, RAGStore, chunk_text, embed_text
from shrewdy.storage import Database


def make_store(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    return db, RAGStore(db)


def test_chunk_text_handles_short_empty_and_invalid_input():
    assert chunk_text("") == []
    assert chunk_text("   \n\t ") == []
    assert chunk_text("short text") == ["short text"]

    with pytest.raises(RAGError, match="chunk_size"):
        chunk_text("hello", chunk_size=0)
    with pytest.raises(RAGError, match="overlap"):
        chunk_text("hello", chunk_size=10, overlap=-1)
    with pytest.raises(RAGError, match="smaller"):
        chunk_text("hello", chunk_size=10, overlap=10)


def test_chunk_text_splits_on_boundaries_with_overlap():
    text = " ".join(f"word{index}" for index in range(200))

    chunks = chunk_text(text, chunk_size=120, overlap=30)

    assert len(chunks) > 2
    assert all(0 < len(chunk) <= 120 for chunk in chunks)
    for chunk in chunks:
        for word in chunk.split():
            assert word.startswith("word")
    first_words = chunks[0].split()
    second_words = chunks[1].split()
    assert first_words[0] == "word0"
    assert first_words[-1] in second_words[:5]
    assert len(set(first_words) & set(second_words)) >= 2
    assert chunks[-1].split()[-1] == "word199"


def test_embed_text_is_deterministic_and_normalized():
    first = embed_text("SQLite vector search")
    second = embed_text("SQLite vector search")

    assert first == second
    assert len(first) == EMBEDDING_DIM
    assert sum(value * value for value in first) == pytest.approx(1.0)


def test_index_document_and_retrieve_top_relevant_chunks(tmp_path):
    db, store = make_store(tmp_path)

    python_result = store.index_document(
        "python.pdf",
        "Python virtual environments isolate project dependencies and pytest runs tests.",
        title="Python Notes",
        metadata={"pages": 1},
    )
    vector_result = store.index_document(
        "vectors.pdf",
        "SQLite vector search with sqlite-vec stores embeddings for chunk retrieval.",
        title="Vector Notes",
    )

    assert python_result["status"] == "indexed"
    assert python_result["chunks"] == 1
    assert vector_result["document_id"] != python_result["document_id"]

    results = store.retrieve("sqlite-vec vector retrieval", top_k=2)

    assert len(results) == 2
    assert results[0]["source"] == "vectors.pdf"
    assert results[0]["kind"] == "document"
    assert results[0]["title"] == "Vector Notes"
    assert "sqlite-vec" in results[0]["content"]
    assert results[0]["chunk_index"] == 0
    assert results[0]["distance"] <= results[1]["distance"]

    with db.connection() as connection:
        virtual_tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE name = 'rag_chunk_vectors'"
            ).fetchall()
        }
    assert virtual_tables == {"rag_chunk_vectors"}


def test_long_document_is_chunked_and_finds_content_from_later_chunk(tmp_path):
    _, store = make_store(tmp_path)
    filler = " ".join(f"filler{index}" for index in range(300))
    text = f"{filler} quantum entanglement links distant particles {filler}"

    indexed = store.index_document("long.pdf", text, title="Long PDF")

    assert indexed["chunks"] > 1
    results = store.retrieve("quantum entanglement distant particles", top_k=1)
    assert len(results) == 1
    assert "quantum entanglement" in results[0]["content"]
    assert results[0]["source"] == "long.pdf"


def test_index_summary_and_chat_summary_alias(tmp_path):
    _, store = make_store(tmp_path)

    first = store.index_summary(
        "We set up the Python .venv and discussed reminders.",
        source="summary-1",
        title="Chat 1",
    )
    second = store.index_chat_summary(
        "We planned PDF extraction with PyMuPDF and fpdf2.",
        source="summary-2",
    )

    assert first["kind"] == "summary"
    assert second["kind"] == "summary"
    results = store.retrieve("PyMuPDF fpdf2 PDF extraction", top_k=1)
    assert results[0]["source"] == "summary-2"
    assert results[0]["kind"] == "summary"


def test_reindexing_same_source_replaces_old_chunks(tmp_path):
    db, store = make_store(tmp_path)
    store.index_document("notes.pdf", "old alpha content", title="Old")

    updated = store.index_document(
        "notes.pdf", "new beta content " * 100, title="New"
    )

    assert updated["chunks"] > 1
    results = store.retrieve("old alpha content", top_k=10)
    assert all("old alpha" not in result["content"] for result in results)
    assert any("new beta" in result["content"] for result in results)
    with db.connection() as connection:
        document_count = connection.execute(
            "SELECT COUNT(*) FROM rag_documents"
        ).fetchone()[0]
    assert document_count == 1


def test_rag_validation_errors(tmp_path):
    _, store = make_store(tmp_path)

    with pytest.raises(RAGError, match="source"):
        store.index_document(" ", "text")
    with pytest.raises(RAGError, match="Document text"):
        store.index_document("doc", " ")
    with pytest.raises(RAGError, match="Summary"):
        store.index_summary(" ")
    with pytest.raises(RAGError, match="query"):
        store.retrieve(" ")
    with pytest.raises(RAGError, match="top_k"):
        store.retrieve("query", top_k=0)
    with pytest.raises(RAGError, match="Database"):
        RAGStore(object())  # type: ignore[arg-type]


def test_rag_store_accepts_db_path_and_module_level_helpers(tmp_path):
    from shrewdy.rag import index_document, index_summary, retrieve

    db_path = tmp_path / "shrewdy.db"
    index_document(db_path, "note.pdf", "Shrewdy supports PyMuPDF PDF extraction.")
    index_summary(db_path, "Summary about sqlite-vec retrieval.", source="s1")

    results = retrieve(db_path, "PyMuPDF extraction", top_k=1)

    assert results[0]["source"] == "note.pdf"


def test_retrieve_returns_empty_without_indexed_documents(tmp_path):
    _, store = make_store(tmp_path)

    assert store.retrieve("anything", top_k=3) == []
    assert store.retrieve("...") == []
