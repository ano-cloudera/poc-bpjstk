-- =============================================================================
-- RAG Metadata Schema DDL
-- Cloudera AI Workbench PoC — LLM RAG Lane
-- =============================================================================
-- Run order: execute after 001_create_ml_schema.sql
--
-- Execution:
--   impala-shell -f sql/002_create_rag_schema.sql
--   OR execute statements via impyla from a CAI Session.
--
-- These tables drive the PDF indexing state machine (rules.md R17) and provide
-- document citation metadata for RAG Tool responses (rules.md R13).
--
-- TODO (CAI environment): Confirm database/schema names and adjust LOCATION
--   clauses if your cluster requires explicit HDFS paths.
-- =============================================================================


-- =============================================================================
-- Database (schema)
-- =============================================================================
CREATE DATABASE IF NOT EXISTS rag_meta
COMMENT 'Metadata for RAG document indexing pipeline, vector index status, and tool audit';


-- =============================================================================
-- rag_meta.pdf_document_registry
-- Source of truth for all PDF documents managed by the RAG pipeline.
--
-- Status state machine (rules.md R17):
--   NEW -> PROCESSING -> INDEXED
--                     -> ERROR (at any step)
--
-- Schema matches BRD Section 13.2 exactly.
-- =============================================================================
CREATE TABLE IF NOT EXISTS rag_meta.pdf_document_registry (
    document_id       STRING    COMMENT 'Unique document identifier (UUID generated at registration)',
    document_name     STRING    COMMENT 'Original filename of the PDF (e.g. Peraturan Operasional.pdf)',
    document_version  STRING    COMMENT 'Document version tag (e.g. v1, v2 — increment on re-upload)',
    source_path       STRING    COMMENT 'Full path to the PDF in file storage (FILE_STORAGE_PATH)',
    category          STRING    COMMENT 'Document category for Qdrant payload filtering (e.g. operasional, regulasi)',
    uploaded_at       TIMESTAMP COMMENT 'Timestamp when the PDF was registered in this table',
    status            STRING    COMMENT 'Processing status: NEW | PROCESSING | INDEXED | ERROR',
    error_message     STRING    COMMENT 'Error details if status is ERROR, null otherwise'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');


-- =============================================================================
-- rag_meta.pdf_chunk_registry
-- One row per text chunk produced by the Chunking Job.
-- Tracks embedding status and stores the vector_id assigned after Qdrant upsert.
--
-- Schema matches BRD Section 13.3 exactly.
-- =============================================================================
CREATE TABLE IF NOT EXISTS rag_meta.pdf_chunk_registry (
    chunk_id          STRING    COMMENT 'Unique chunk identifier (UUID)',
    document_id       STRING    COMMENT 'FK to rag_meta.pdf_document_registry.document_id',
    document_version  STRING    COMMENT 'Document version at the time this chunk was produced',
    page_number       INT       COMMENT 'Source PDF page number (1-indexed)',
    section_name      STRING    COMMENT 'Detected section heading if available, null otherwise',
    chunk_text        STRING    COMMENT 'The raw text content of this chunk',
    vector_id         STRING    COMMENT 'Qdrant point ID assigned after vector upsert (null until upserted)',
    embedding_status  STRING    COMMENT 'Embedding status: PENDING | EMBEDDED | ERROR',
    created_at        TIMESTAMP COMMENT 'Timestamp when this chunk row was inserted'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');


-- =============================================================================
-- rag_meta.vector_index_status
-- Tracks the Qdrant collection-level indexing result for each document version.
-- Written by the Vector Upsert Job after completing a batch upsert.
--
-- Schema matches BRD Section 13.4 exactly.
-- =============================================================================
CREATE TABLE IF NOT EXISTS rag_meta.vector_index_status (
    index_id             STRING    COMMENT 'Unique index event identifier (UUID)',
    document_id          STRING    COMMENT 'FK to rag_meta.pdf_document_registry.document_id',
    document_version     STRING    COMMENT 'Document version that was indexed',
    qdrant_collection    STRING    COMMENT 'Qdrant collection name where vectors were upserted',
    indexed_chunk_count  INT       COMMENT 'Number of chunks successfully upserted in this run',
    status               STRING    COMMENT 'Indexing result: INDEXED | ERROR',
    indexed_at           TIMESTAMP COMMENT 'Timestamp when this indexing event completed',
    error_message        STRING    COMMENT 'Error details if status is ERROR, null otherwise'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');


-- =============================================================================
-- rag_meta.tool_call_audit
-- Audit log for every call to Forecast Tool, RAG Tool, and Combined Tool.
-- Written by the Tool Server after each tool invocation (rules.md R16).
--
-- Schema matches BRD Section 13.5 exactly.
-- =============================================================================
CREATE TABLE IF NOT EXISTS rag_meta.tool_call_audit (
    request_id        STRING    COMMENT 'Unique request identifier (UUID generated per tool call)',
    user_id           STRING    COMMENT 'User identifier from Open WebUI session, or "anonymous"',
    tool_name         STRING    COMMENT 'Tool called: get_forecast_result | search_regulation | answer_forecast_with_regulation_context',
    question          STRING    COMMENT 'User question text (truncated to 2000 chars if needed)',
    status            STRING    COMMENT 'Tool call result: SUCCESS | ERROR',
    response_time_ms  INT       COMMENT 'End-to-end response latency in milliseconds',
    created_at        TIMESTAMP COMMENT 'Timestamp when the tool call was received'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');
