"""Oracle Generative AI standards search agent.

This script has two jobs:

1. Ingest prebuilt standards artifacts into Oracle Database Vector Search.
   The artifacts are JSONL files produced outside this app. The preferred file
   is a chunks file, but a corpus file can be split into chunks here as a
   fallback.

2. Run a small LangChain ReAct agent that answers questions by searching the
   Oracle vector table. The LLM and embedding calls use the OpenAI Python SDK
   against OCI Generative AI's OpenAI-compatible endpoint.

Common commands:

    # Ask one question and exit.
    python GenAI_Agent_code.py "What are the standards participation rules?"

    # Start an interactive terminal chat.
    python GenAI_Agent_code.py

    # Ingest a folder containing standards chunks/corpus JSONL files.
    python GenAI_Agent_code.py --ingest-folder /path/to/standards_artifacts

Required environment:

    OCI_GENAI_API_KEY             API key for OCI Generative AI.
    OCI_GENAI_PROJECT_OCID        OCI Generative AI project OCID.

Common optional environment:

    ORACLE_USER                   Oracle DB user; defaults to "vector".
    ORACLE_PASSWORD               Oracle DB password; defaults to "vector".
    ORACLE_DSN                    Oracle DB DSN; defaults to localhost FREEPDB1.
    ORACLE_VECTOR_TABLE           Vector table name; defaults to AGENTICS_AI.
    OCI_OPENAI_BASE_URL           OCI OpenAI-compatible API base URL.
    OCI_GENAI_MODEL_ID            Chat model id.
    OCI_GENAI_EMBEDDING_MODEL_ID  Embedding model id.

Security note:

    The API key and project-specific values are read only from the server-side
    environment. Do not place them in browser code, committed files, logs, or
    test fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import oracledb
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, Tool, create_react_agent
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.llms import LLM
from langchain.memory import ConversationBufferMemory
from langchain.schema import AIMessage, HumanMessage
from langchain_community.vectorstores import OracleVS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import PromptTemplate
from pydantic import PrivateAttr


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_ORACLE_USER = "vector"
DEFAULT_ORACLE_PASSWORD = "vector"
DEFAULT_ORACLE_DSN = "localhost:1521/FREEPDB1"
DEFAULT_VECTOR_TABLE = "AGENTICS_AI"
# These metadata table names preserve the schema created by earlier ingestion
# runs. Set STANDARDS_PAGES_TABLE or STANDARDS_CHUNKS_TABLE to override them.
DEFAULT_STANDARDS_PAGES_TABLE = "STANDARDS_CRAWL_PAGES"
DEFAULT_STANDARDS_CHUNKS_TABLE = "STANDARDS_CRAWL_CHUNKS"
DEFAULT_STANDARDS_CHUNK_SIZE = 1500
DEFAULT_STANDARDS_CHUNK_OVERLAP = 200
OCI_OPENAI_BASE_URL = (
    "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/openai/v1"
)
ALLOWED_OCI_GENAI_MODELS = {
    "openai.gpt-5.5",
    "openai.gpt-5.5-pro",
    "openai.gpt-5.4",
    "openai.gpt-5.4-pro",
    "openai.gpt-5.4-mini",
    "openai.gpt-5.4-nano",
    "openai.gpt-oss-120b",
    "openai.gpt-oss-20b",
}
ALLOWED_OCI_GENAI_EMBEDDING_MODELS = {
    "openai.text-embedding-3-small",
    "openai.text-embedding-3-large",
}
DEFAULT_OCI_GENAI_MODEL_ID = "openai.gpt-oss-120b"
DEFAULT_OCI_GENAI_EMBEDDING_MODEL_ID = "openai.text-embedding-3-small"
DEFAULT_OCI_GENAI_EMBEDDING_DIMENSIONS = 1536


# ---------------------------------------------------------------------------
# Runtime and database helpers
# ---------------------------------------------------------------------------

@dataclass
class AgentRuntime:
    """Objects needed after startup to run prompts or inspect vector rows."""

    agent_executor: AgentExecutor
    connection: oracledb.Connection
    vector_store: OracleVS


def create_db_connection() -> oracledb.Connection:
    """Create an Oracle DB connection from ORACLE_* environment settings."""
    return oracledb.connect(
        user=os.getenv("ORACLE_USER", DEFAULT_ORACLE_USER),
        password=os.getenv("ORACLE_PASSWORD", DEFAULT_ORACLE_PASSWORD),
        dsn=os.getenv("ORACLE_DSN", DEFAULT_ORACLE_DSN),
    )


def _validated_identifier(identifier: str) -> str:
    """Validate table names before interpolating them into SQL strings."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", identifier):
        raise ValueError(f"Invalid SQL identifier: {identifier!r}")
    return identifier.upper()


def fetch_sample_documents(
    connection: oracledb.Connection,
    table_name: str = DEFAULT_VECTOR_TABLE,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Return a few rows from the vector table for quick smoke testing."""
    safe_table_name = _validated_identifier(table_name)
    with connection.cursor() as cursor:
        cursor.execute(
            f"SELECT * FROM {safe_table_name} WHERE ROWNUM <= :limit",
            limit=limit,
        )
        columns = [column[0].lower() for column in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]


def validate_oci_genai_model_id(model_id: str) -> str:
    """Validate that the configured model is one of the allowed OCI models."""
    if model_id not in ALLOWED_OCI_GENAI_MODELS:
        allowed = ", ".join(sorted(ALLOWED_OCI_GENAI_MODELS))
        raise RuntimeError(
            f"Unsupported OCI GenAI model {model_id!r}. Use one of: {allowed}"
        )
    return model_id


# ---------------------------------------------------------------------------
# Embeddings and Oracle Vector Store
# ---------------------------------------------------------------------------

def validate_oci_genai_embedding_model_id(model_id: str) -> str:
    """Validate that the configured model supports OCI text embeddings."""
    if model_id not in ALLOWED_OCI_GENAI_EMBEDDING_MODELS:
        allowed = ", ".join(sorted(ALLOWED_OCI_GENAI_EMBEDDING_MODELS))
        raise RuntimeError(
            f"Unsupported OCI GenAI embedding model {model_id!r}. "
            f"Use one of: {allowed}. The openai.gpt-* and openai.gpt-oss-* "
            "models are chat models and do not support TextEmbeddings."
        )
    return model_id


def get_oci_genai_model_id(
    env_var: str = "OCI_GENAI_MODEL_ID",
    default: str = DEFAULT_OCI_GENAI_MODEL_ID,
) -> str:
    """Return a validated OCI Generative AI model id from the environment."""
    return validate_oci_genai_model_id(os.getenv(env_var, default))


def get_oci_genai_embedding_model_id() -> str:
    """Return a validated OCI Generative AI embedding model id."""
    return validate_oci_genai_embedding_model_id(
        os.getenv("OCI_GENAI_EMBEDDING_MODEL_ID", DEFAULT_OCI_GENAI_EMBEDDING_MODEL_ID)
    )


def _batches(items: List[str], batch_size: int) -> Iterable[List[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


class OCIOpenAICompatibleEmbeddings(Embeddings):
    """
    LangChain embeddings adapter backed by OCI's OpenAI-compatible endpoint.

    OracleVS expects a LangChain Embeddings object. This adapter keeps that
    interface while routing calls through the OpenAI SDK client configured for
    OCI Generative AI.
    """

    def __init__(
        self,
        api_key: str,
        model_id: str,
        batch_size: int = 16,
        dimensions: int = DEFAULT_OCI_GENAI_EMBEDDING_DIMENSIONS,
    ) -> None:
        self.model_id = validate_oci_genai_embedding_model_id(model_id)
        self.batch_size = batch_size
        self.dimensions = dimensions
        self._client = create_oci_openai_client(api_key)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Embed texts in batches to avoid oversized embedding requests."""
        if not texts:
            return []

        embeddings: List[List[float]] = []
        for batch in _batches(texts, self.batch_size):
            response = self._client.embeddings.create(
                model=self.model_id,
                input=batch,
                dimensions=self.dimensions,
            )
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed document chunks with the configured OCI embedding model."""
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        """Embed one query string for similarity search."""
        return self._embed([text])[0]


def setup_vector_store(connection: oracledb.Connection) -> OracleVS:
    """
    Create the OracleVS wrapper around the configured vector table.

    OracleVS calls the embedding function during initialization to determine
    embedding dimensions, so this is also where network/configuration problems
    with OCI embeddings surface.
    """
    embedding_model_id = get_oci_genai_embedding_model_id()
    embeddings = OCIOpenAICompatibleEmbeddings(
        api_key=get_required_oci_genai_api_key(),
        model_id=embedding_model_id,
        batch_size=int(os.getenv("OCI_GENAI_EMBEDDING_BATCH_SIZE", "16")),
        dimensions=int(
            os.getenv(
                "OCI_GENAI_EMBEDDING_DIMENSIONS",
                str(DEFAULT_OCI_GENAI_EMBEDDING_DIMENSIONS),
            )
        ),
    )
    try:
        vector_store = OracleVS(
            client=connection,
            embedding_function=embeddings,
            table_name=os.getenv("ORACLE_VECTOR_TABLE", DEFAULT_VECTOR_TABLE),
            distance_strategy=DistanceStrategy.COSINE,
        )
    except RuntimeError as exc:
        cause = exc.__cause__
        cause_module = cause.__class__.__module__ if cause else ""
        if cause_module.startswith("openai") or cause_module.startswith("httpx"):
            raise RuntimeError(
                "Could not initialize the vector store because the OCI "
                "OpenAI-compatible embeddings endpoint was unreachable. Check "
                "that VPN/network access is connected and OCI_OPENAI_BASE_URL "
                "is set to the us-chicago-1 /openai/v1 endpoint."
            ) from exc
        raise
    print(f"Oracle Vector Store ready with embedding model {embedding_model_id}")
    return vector_store


# ---------------------------------------------------------------------------
# Standards folder ingestion
# ---------------------------------------------------------------------------

def _standards_pages_table_name() -> str:
    """Return the metadata page table name."""
    return _validated_identifier(
        os.getenv("STANDARDS_PAGES_TABLE", DEFAULT_STANDARDS_PAGES_TABLE)
    )


def _standards_chunks_table_name() -> str:
    """Return the metadata chunk table name."""
    return _validated_identifier(
        os.getenv("STANDARDS_CHUNKS_TABLE", DEFAULT_STANDARDS_CHUNKS_TABLE)
    )


def ensure_standards_ingest_tables(connection: oracledb.Connection) -> None:
    """
    Create metadata tables that track source pages and chunk ids.

    The actual vector text and embeddings are stored by OracleVS in
    ORACLE_VECTOR_TABLE. These metadata tables let repeated ingestion replace
    old chunks for a source URL instead of piling up duplicates.
    """
    pages_table = _standards_pages_table_name()
    chunks_table = _standards_chunks_table_name()
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            BEGIN
                EXECUTE IMMEDIATE '
                    CREATE TABLE {pages_table} (
                        url_hash VARCHAR2(64) PRIMARY KEY,
                        url VARCHAR2(4000) NOT NULL,
                        title VARCHAR2(1000),
                        content_hash VARCHAR2(64),
                        status_code NUMBER,
                        fetched_at TIMESTAMP DEFAULT SYSTIMESTAMP,
                        error CLOB,
                        chunk_count NUMBER DEFAULT 0
                    )
                ';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -955 THEN
                        RAISE;
                    END IF;
            END;
            """
        )
        cursor.execute(
            f"""
            BEGIN
                EXECUTE IMMEDIATE '
                    CREATE TABLE {chunks_table} (
                        source_id VARCHAR2(512) PRIMARY KEY,
                        vector_id VARCHAR2(32),
                        url_hash VARCHAR2(64) NOT NULL,
                        url VARCHAR2(4000) NOT NULL,
                        content_hash VARCHAR2(64) NOT NULL,
                        chunk_index NUMBER NOT NULL,
                        created_at TIMESTAMP DEFAULT SYSTIMESTAMP
                    )
                ';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -955 THEN
                        RAISE;
                    END IF;
            END;
            """
        )
    connection.commit()


def _hash_text(value: str) -> str:
    """Return a stable SHA-256 hash for source ids and content fingerprints."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _chunk_text(
    text: str,
    chunk_size: int = DEFAULT_STANDARDS_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_STANDARDS_CHUNK_OVERLAP,
) -> List[str]:
    """
    Split long corpus text into overlapping chunks suitable for embeddings.

    Pre-chunked JSONL artifacts use their existing chunks. This fallback is
    used only when ingesting a corpus-style JSONL file.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n{2,}", text)]
    chunks: List[str] = []
    current = ""

    for paragraph in paragraphs:
        if not paragraph:
            continue
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(paragraph):
                chunks.append(paragraph[start : start + chunk_size].strip())
                start += chunk_size - chunk_overlap
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            overlap = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{overlap}\n\n{paragraph}".strip()

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if len(chunk) >= 80]


def _delete_existing_page_chunks(
    connection: oracledb.Connection,
    vector_store: OracleVS,
    url_hash: str,
) -> None:
    """Delete vector rows and metadata rows for a previously ingested source."""
    chunks_table = _standards_chunks_table_name()
    with connection.cursor() as cursor:
        cursor.execute(
            f"SELECT source_id FROM {chunks_table} WHERE url_hash = :url_hash",
            url_hash=url_hash,
        )
        source_ids = [row[0] for row in cursor.fetchall()]

    if source_ids:
        vector_store.delete(ids=source_ids)

    with connection.cursor() as cursor:
        cursor.execute(
            f"DELETE FROM {chunks_table} WHERE url_hash = :url_hash",
            url_hash=url_hash,
        )
    connection.commit()


def _record_standards_page(
    connection: oracledb.Connection,
    url: str,
    title: str,
    content_hash: Optional[str],
    status_code: Optional[int],
    error: Optional[str],
    chunk_count: int,
) -> None:
    """Upsert one source-page metadata record after ingestion."""
    pages_table = _standards_pages_table_name()
    url_hash = _hash_text(url)
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            MERGE INTO {pages_table} target
            USING (
                SELECT
                    :url_hash AS url_hash,
                    :url AS url,
                    :title AS title,
                    :content_hash AS content_hash,
                    :status_code AS status_code,
                    :error AS error,
                    :chunk_count AS chunk_count
                FROM dual
            ) source
            ON (target.url_hash = source.url_hash)
            WHEN MATCHED THEN
                UPDATE SET
                    target.url = source.url,
                    target.title = source.title,
                    target.content_hash = source.content_hash,
                    target.status_code = source.status_code,
                    target.fetched_at = SYSTIMESTAMP,
                    target.error = source.error,
                    target.chunk_count = source.chunk_count
            WHEN NOT MATCHED THEN
                INSERT (
                    url_hash,
                    url,
                    title,
                    content_hash,
                    status_code,
                    error,
                    chunk_count
                )
                VALUES (
                    source.url_hash,
                    source.url,
                    source.title,
                    source.content_hash,
                    source.status_code,
                    source.error,
                    source.chunk_count
                )
            """,
            url_hash=url_hash,
            url=url[:4000],
            title=title[:1000] if title else None,
            content_hash=content_hash,
            status_code=status_code,
            error=error,
            chunk_count=chunk_count,
        )
    connection.commit()


def _record_standards_chunks(
    connection: oracledb.Connection,
    url: str,
    content_hash: str,
    source_ids: List[str],
    vector_ids: List[str],
) -> None:
    """Record the mapping from stable source ids to OracleVS vector ids."""
    chunks_table = _standards_chunks_table_name()
    url_hash = _hash_text(url)
    rows = [
        (
            source_id,
            vector_id,
            url_hash,
            url[:4000],
            content_hash,
            chunk_index,
        )
        for chunk_index, (source_id, vector_id) in enumerate(zip(source_ids, vector_ids))
    ]
    if not rows:
        return

    with connection.cursor() as cursor:
        cursor.executemany(
            f"""
            INSERT INTO {chunks_table} (
                source_id,
                vector_id,
                url_hash,
                url,
                content_hash,
                chunk_index
            )
            VALUES (:1, :2, :3, :4, :5, :6)
            """,
            rows,
        )
    connection.commit()


def _iter_jsonl_records(path: Path) -> Iterable[Dict[str, Any]]:
    """Yield dictionary records from a JSONL file with line-level errors."""
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
            if isinstance(record, dict):
                yield record


def _find_folder_ingest_file(folder: Path, source: str) -> Tuple[Path, str]:
    """
    Pick the standards artifact file to ingest.

    In auto mode, chunk files are preferred because they were prepared by the
    external crawl pipeline. Corpus files are accepted as a fallback and split
    locally with _chunk_text().
    """
    if not folder.exists() or not folder.is_dir():
        raise ValueError(f"Ingest folder does not exist or is not a directory: {folder}")

    normalized_source = source.lower()
    if normalized_source not in {"auto", "chunks", "corpus"}:
        raise ValueError("--ingest-source must be one of: auto, chunks, corpus")

    candidates: List[Tuple[str, Path]] = []
    for path in sorted(folder.rglob("*.jsonl")):
        name = path.name.lower()
        if "chunk" in name:
            candidates.append(("chunks", path))
        elif "corpus" in name:
            candidates.append(("corpus", path))

    if normalized_source == "auto":
        for preferred in ("chunks", "corpus"):
            for kind, path in candidates:
                if kind == preferred:
                    return path, kind
    else:
        for kind, path in candidates:
            if kind == normalized_source:
                return path, kind

    raise ValueError(f"No {normalized_source} JSONL file found under {folder}")


def _folder_record_to_metadata(record: Dict[str, Any], source_kind: str) -> Dict[str, Any]:
    """Normalize artifact fields into metadata stored with each vector row."""
    nested_metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    metadata = {
        "source_type": "standards_folder",
        "source_kind": source_kind,
        "source_url": record.get("source_url") or record.get("url"),
        "title": record.get("title") or nested_metadata.get("original_title"),
        "doc_id": record.get("doc_id"),
        "chunk_id": record.get("chunk_id"),
        "chunk_index": record.get("chunk_index"),
        "chunk_count": record.get("chunk_count"),
        "app_area": record.get("app_area"),
        "content_type": record.get("content_type"),
        "captured_at": record.get("captured_at"),
        "headings": nested_metadata.get("headings"),
        "table_count": nested_metadata.get("table_count"),
        "link_count": nested_metadata.get("link_count"),
    }
    return {key: value for key, value in metadata.items() if value is not None}


def _records_from_folder_file(
    ingest_file: Path,
    source_kind: str,
    max_records: Optional[int],
) -> List[Dict[str, Any]]:
    """
    Convert chunk/corpus JSONL records into vector-ready records.

    Each returned record has a stable source_id, a source_url for grouping and
    replacement, plain text to embed, and metadata that RAG answers can cite.
    """
    records: List[Dict[str, Any]] = []
    for record in _iter_jsonl_records(ingest_file):
        text = str(record.get("text") or "").strip()
        if not text:
            continue

        if source_kind == "chunks":
            source_id = str(record.get("chunk_id") or "").strip()
            if not source_id:
                doc_id = str(record.get("doc_id") or _hash_text(text)[:16])
                chunk_index = int(record.get("chunk_index") or len(records))
                source_id = f"{doc_id}_chunk_{chunk_index:04d}"
            vector_records = [
                {
                    "source_id": source_id,
                    "source_url": record.get("source_url") or "folder://unknown",
                    "title": record.get("title") or source_id,
                    "text": text,
                    "metadata": _folder_record_to_metadata(record, source_kind),
                }
            ]
        else:
            doc_id = str(record.get("doc_id") or _hash_text(text)[:16])
            source_url = record.get("source_url") or "folder://unknown"
            title = record.get("title") or doc_id
            chunks = _chunk_text(text)
            vector_records = [
                {
                    "source_id": f"{doc_id}_chunk_{index:04d}",
                    "source_url": source_url,
                    "title": title,
                    "text": chunk,
                    "metadata": {
                        **_folder_record_to_metadata(record, source_kind),
                        "chunk_index": index,
                        "chunk_count": len(chunks),
                    },
                }
                for index, chunk in enumerate(chunks)
            ]

        for vector_record in vector_records:
            records.append(vector_record)
            if max_records is not None and len(records) >= max_records:
                return records

    return records


def ingest_standards_folder(
    connection: oracledb.Connection,
    vector_store: OracleVS,
    folder: Union[str, Path],
    source: str = "auto",
    max_records: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ingest standards artifacts from a folder into Oracle Vector Search.

    The function groups records by source_url, deletes any existing chunks for
    that source, embeds the new chunk text through OracleVS, and stores page and
    chunk metadata for future replacement runs.
    """
    ensure_standards_ingest_tables(connection)
    ingest_file, source_kind = _find_folder_ingest_file(Path(folder).expanduser(), source)
    records = _records_from_folder_file(ingest_file, source_kind, max_records)
    stats: Dict[str, Any] = {
        "source_file": str(ingest_file),
        "source_kind": source_kind,
        "records_read": len(records),
        "pages_ingested": 0,
        "chunks_added": 0,
    }

    grouped_records: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        grouped_records.setdefault(str(record["source_url"]), []).append(record)

    for source_url, page_records in grouped_records.items():
        page_title = str(page_records[0].get("title") or source_url)
        page_text = "\n\n".join(str(record["text"]) for record in page_records)
        content_hash = _hash_text(page_text)

        _delete_existing_page_chunks(connection, vector_store, _hash_text(source_url))
        source_ids = [str(record["source_id"]) for record in page_records]
        texts = [str(record["text"]) for record in page_records]
        metadatas = [
            {
                **record["metadata"],
                "source_url": source_url,
                "title": page_title,
                "content_hash": content_hash,
            }
            for record in page_records
        ]
        vector_ids = vector_store.add_texts(texts, metadatas=metadatas, ids=source_ids)
        _record_standards_chunks(
            connection,
            source_url,
            content_hash,
            source_ids,
            vector_ids,
        )
        _record_standards_page(
            connection,
            source_url,
            page_title,
            content_hash,
            None,
            None,
            len(page_records),
        )

        stats["pages_ingested"] += 1
        stats["chunks_added"] += len(page_records)
        print(f"Ingested {source_url} ({len(page_records)} chunks)")

    return stats


def rag_search(query: str, vector_store: OracleVS) -> str:
    """
    Run similarity search and format retrieved chunks for the agent.

    Source URL and title metadata are included in the observation so the final
    answer can explain where the information came from.
    """
    docs = vector_store.similarity_search(query, k=5)
    formatted_docs = []
    for doc in docs:
        source_url = doc.metadata.get("source_url") or doc.metadata.get("source")
        title = doc.metadata.get("title")
        if source_url:
            source = f"Source: {source_url}"
            if title:
                source = f"{source}\nTitle: {title}"
            formatted_docs.append(f"{source}\n{doc.page_content}")
        else:
            formatted_docs.append(doc.page_content)
    return "\n\n".join(formatted_docs)


def format_chat_history(memory_vars: Dict[str, Any]) -> str:
    """Format the last few messages from the chat history for the prompt."""
    chat_history = memory_vars.get("chat_history", [])
    formatted_lines = []
    for message in chat_history[-6:]:
        if isinstance(message, HumanMessage):
            formatted_lines.append(f"Human: {message.content}")
        elif isinstance(message, AIMessage):
            formatted_lines.append(f"Assistant: {message.content}")
    return "\n".join(formatted_lines)


def get_required_oci_genai_api_key() -> str:
    """Return the OCI Generative AI API key from the server-side environment."""
    api_key = os.getenv("OCI_GENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OCI_GENAI_API_KEY. Set this server-side environment variable "
            "to your OCI Generative AI API key before starting the app."
        )
    return api_key


def get_oci_genai_project_ocid() -> str:
    """Return the required OCI Generative AI project OCID."""
    project_ocid = os.getenv("OCI_GENAI_PROJECT_OCID")
    if not project_ocid:
        raise RuntimeError(
            "Missing OCI_GENAI_PROJECT_OCID. Copy .env.example to .env and set "
            "the OCID for the OCI Generative AI project that has access to the "
            "configured model."
        )
    return project_ocid


# ---------------------------------------------------------------------------
# OCI Generative AI OpenAI-compatible client and LLM adapter
# ---------------------------------------------------------------------------

def get_oci_openai_base_url() -> str:
    """Return the configured OCI OpenAI-compatible base URL."""
    return os.getenv("OCI_OPENAI_BASE_URL", OCI_OPENAI_BASE_URL)


def create_oci_openai_client(api_key: str) -> Any:
    """
    Create an OpenAI SDK client pointed at OCI Generative AI.

    The OpenAI SDK is used only as a protocol-compatible client. Requests are
    sent to OCI_OPENAI_BASE_URL and include OCI_GENAI_PROJECT_OCID via the
    OpenAI client's project field.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'openai'. Install the OpenAI Python SDK in this "
            "environment, for example: pip install -r requirements.txt"
        ) from exc

    return OpenAI(
        api_key=api_key,
        base_url=get_oci_openai_base_url(),
        project=get_oci_genai_project_ocid(),
    )


class OCIOpenAICompatibleLLM(LLM):
    """
    LangChain LLM adapter for OCI's OpenAI-compatible chat completions API.

    LangChain's ReAct agent calls _call() with a rendered prompt. This adapter
    wraps that prompt in a single chat message and sends it through the OpenAI
    SDK client configured for OCI.
    """

    model_id: str = DEFAULT_OCI_GENAI_MODEL_ID
    temperature: float = 0
    max_tokens: int = 700
    _client: Any = PrivateAttr(default=None)

    @classmethod
    def from_api_key(cls, api_key: str, **kwargs: Any) -> "OCIOpenAICompatibleLLM":
        """Build the adapter without storing the raw API key on the model."""
        llm = cls(**kwargs)
        llm._client = create_oci_openai_client(api_key)
        return llm

    @property
    def _llm_type(self) -> str:
        return "oci-openai-compatible"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "base_url": get_oci_openai_base_url(),
            "project": get_oci_genai_project_ocid(),
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Send the LangChain prompt through the OpenAI SDK chat API."""
        if self._client is None:
            raise RuntimeError("OCI OpenAI client has not been initialized.")

        request: Dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if stop:
            request["stop"] = stop

        response = self._client.chat.completions.create(**request)
        message = response.choices[0].message
        return message.content or ""


def initialize_llm() -> OCIOpenAICompatibleLLM:
    """Initialize the chat model from OCI_GENAI_* environment settings."""
    return OCIOpenAICompatibleLLM.from_api_key(
        get_required_oci_genai_api_key(),
        model_id=get_oci_genai_model_id(),
        temperature=float(os.getenv("OCI_GENAI_TEMPERATURE", "0")),
        max_tokens=int(os.getenv("OCI_GENAI_MAX_TOKENS", "700")),
    )


def format_openai_sdk_error(error: Exception) -> str:
    """Return a concise troubleshooting message without exposing credentials."""
    status_code = getattr(error, "status_code", None)
    request_id = getattr(error, "request_id", None)
    message = getattr(error, "message", str(error))

    if status_code in {401, 403}:
        return (
            f"OCI Generative AI request failed with HTTP {status_code}.\n\n"
            f"Message: {message}\n"
            f"Endpoint: {get_oci_openai_base_url()}\n"
            f"Project: {get_oci_genai_project_ocid()}\n"
            f"Request id: {request_id or 'not available'}\n\n"
            "Check that OCI_GENAI_API_KEY is set server-side, active, allowed "
            "for this project and region, and not exposed in client code or logs."
        )

    if status_code:
        return f"OCI Generative AI request failed with HTTP {status_code}: {message}"

    return f"OCI Generative AI request failed: {message}"


# ---------------------------------------------------------------------------
# LangChain agent
# ---------------------------------------------------------------------------

def create_agent_prompt() -> str:
    """
    Return the ReAct prompt used by the standards search agent.

    The prompt intentionally exposes only one tool, RAG Search, so the model's
    behavior stays focused on retrieving and summarizing standards content.
    """
    return """
    You are an assistant that answers questions using the standards documents in the vector store.

    Previous Chat History:
    {chat_history}

    STRICT FORMAT RULES:
    1. NEVER respond directly after "Thought:" - ALWAYS follow with either "Action:" or "Final Answer:"
    2. NEVER combine Action and Final Answer in the same response
    3. Use "RAG Search" when the answer depends on standards content or source details.
    4. If the retrieved documents do not contain enough information, say what is missing.

    Available tools:
    {tools}

    Valid actions: {tool_names}

    Use the following format:
    Question: {input}
    Thought: [your reasoning]
    Action: [tool name]
    Action Input: [tool input]
    Observation: [tool result]
    ... (repeat Action/Action Input/Observation if needed)
    Thought: [your conclusion]
    Final Answer: [your response to the user]

    Begin!
    Question: {input}
    Thought:{agent_scratchpad}
    """


def setup_agent(
    vector_store: OracleVS,
    model: LLM,
) -> AgentExecutor:
    """Create the single-tool RAG agent and attach conversational memory."""
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    tools = [
        Tool(
            name="RAG Search",
            func=lambda query: rag_search(query, vector_store),
            description="Search the standards document vector store for relevant information.",
        ),
    ]

    tool_names = [tool.name for tool in tools]
    prompt = PromptTemplate.from_template(create_agent_prompt()).partial(
        tools="\n".join(f"{tool.name}: {tool.description}" for tool in tools),
        tool_names=", ".join(tool_names),
        chat_history=lambda: format_chat_history(memory.load_memory_variables({})),
    )

    agent = create_react_agent(model, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        max_iterations=15,
        handle_parsing_errors=True,
        output_key="output",
    )
    return agent_executor


def initialize_runtime() -> AgentRuntime:
    """
    Build the online runtime used for prompt answering.

    This path opens the database, initializes embeddings/vector search, creates
    the OCI chat LLM, and wires them into the LangChain agent.
    """
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

    connection = create_db_connection()
    print("Database connection established")

    vector_store = setup_vector_store(connection)
    print("Oracle LangChain Vector Store initialized")

    model = initialize_llm()
    print("LLM model initialized")

    agent_executor = setup_agent(vector_store, model)
    print("Agent is ready to use!")

    return AgentRuntime(
        agent_executor=agent_executor,
        connection=connection,
        vector_store=vector_store,
    )


def ask_agent(agent_executor: AgentExecutor, prompt: str) -> str:
    """Invoke the agent for one prompt and return the final answer text."""
    try:
        response = agent_executor.invoke({"input": prompt})
        return response.get("output", "")
    except Exception as error:
        if error.__class__.__module__.startswith("openai"):
            return format_openai_sdk_error(error)
        raise


def print_agent_response(agent_executor: AgentExecutor, prompt: str) -> None:
    """Ask the agent and print the response."""
    response = ask_agent(agent_executor, prompt)
    print("\nResponse:\n", response)


def interactive_chat(runtime: AgentRuntime) -> None:
    """Run a blocking terminal chat loop until the user types exit/quit/q."""
    print("\nType a question for the agent, or type 'exit' to quit.")
    while True:
        prompt = input("\nYou: ").strip()
        if prompt.lower() in {"exit", "quit", "q"}:
            break
        if not prompt:
            continue
        print_agent_response(runtime.agent_executor, prompt)


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for prompt answering, sampling, and folder ingestion."""
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
    parser = argparse.ArgumentParser(
        description="Run the OCI Generative AI standards search agent.",
        epilog=(
            "Examples:\n"
            "  python GenAI_Agent_code.py \"What is the OEE standards process?\"\n"
            "  python GenAI_Agent_code.py --ingest-folder ./standards_artifacts\n"
            "  python GenAI_Agent_code.py --ingest-folder ./standards_artifacts "
            "--ingest-source chunks --ingest-max-records 20"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional prompt to ask once. If omitted, starts interactive chat.",
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="Print sample rows from the vector table before running prompts.",
    )
    parser.add_argument(
        "--ingest-folder",
        help="Folder containing standards corpus/chunks JSONL files to embed.",
    )
    parser.add_argument(
        "--ingest-source",
        choices=["auto", "chunks", "corpus"],
        default="auto",
        help="Which folder artifact to ingest. Auto prefers chunks, then corpus.",
    )
    parser.add_argument(
        "--ingest-max-records",
        type=int,
        help="Maximum chunk records to ingest from the folder, useful for tests.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Script entry point.

    Ingestion mode exits after loading artifacts. Otherwise, the script starts
    the agent runtime and either answers one prompt or enters interactive chat.
    """
    args = parse_args()

    if args.ingest_folder:
        load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
        connection = create_db_connection()
        try:
            print("Database connection established")
            vector_store = setup_vector_store(connection)
            print("Oracle LangChain Vector Store initialized")
            stats = ingest_standards_folder(
                connection=connection,
                vector_store=vector_store,
                folder=args.ingest_folder,
                source=args.ingest_source,
                max_records=args.ingest_max_records,
            )
            print(
                "Folder ingestion complete: "
                f"{stats['records_read']} records read from {stats['source_kind']}, "
                f"{stats['pages_ingested']} pages ingested, "
                f"{stats['chunks_added']} chunks added."
            )
            print(f"Source file: {stats['source_file']}")
        finally:
            connection.close()
        return

    try:
        runtime = initialize_runtime()
    except RuntimeError as error:
        print(f"Configuration error:\n{error}")
        return

    try:
        if args.show_samples:
            print("Sample documents:")
            for row in fetch_sample_documents(runtime.connection):
                print(row)

        if args.prompt:
            print_agent_response(runtime.agent_executor, " ".join(args.prompt))
        else:
            interactive_chat(runtime)
    finally:
        runtime.connection.close()


if __name__ == "__main__":
    main()
