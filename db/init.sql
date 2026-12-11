CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Project Workspaces (isolated notebooks / courses)
CREATE TABLE projects (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    system_instructions TEXT DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);

-- Seed a default workspace so CLI ingestion works immediately
INSERT INTO projects (id, name, description)
VALUES (1, 'Default Workspace', 'Primary academic knowledge workspace')
ON CONFLICT DO NOTHING;

SELECT setval(
    pg_get_serial_sequence('projects', 'id'),
    COALESCE((SELECT MAX(id) FROM projects), 1),
    true
);

-- 2. Documents with per-project SHA-256 deduplication & async status tracking
CREATE TABLE documents (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    sha256_hash CHAR(64) NOT NULL,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    file_type TEXT NOT NULL DEFAULT 'pdf',
    domain TEXT,
    pub_year INT,
    status TEXT NOT NULL DEFAULT 'ready'
        CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    error_message TEXT,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE (project_id, sha256_hash)
);

CREATE INDEX idx_documents_project_id ON documents (project_id);
CREATE INDEX idx_documents_status ON documents (project_id, status);

-- 3. Parent sections (packed context windows for synthesis & reranking)
CREATE TABLE parent_chunks (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_title TEXT,
    page_start INT,
    page_end INT,
    content TEXT NOT NULL,
    token_count INT NOT NULL,
    bbox_provenance JSONB DEFAULT '[]'::jsonb
);

CREATE INDEX idx_parent_project_doc ON parent_chunks (project_id, document_id);

-- 4. Child chunks (sharp retrieval targets: 16-bit halfvec + English tsvector)
CREATE TABLE child_chunks (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_id BIGINT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding halfvec(1024) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX idx_child_embedding_hnsw
    ON child_chunks USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_child_tsv_gin ON child_chunks USING gin (tsv);
CREATE INDEX idx_child_project_doc ON child_chunks (project_id, document_id);
CREATE INDEX idx_child_parent_id ON child_chunks (parent_id);

-- 5. Epistemic Knowledge Graph (project-scoped for multi-hop PPR & conflict checks)
CREATE TABLE kg_entities (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    canonical_name TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    embedding halfvec(1024),
    UNIQUE (project_id, canonical_name)
);

CREATE INDEX idx_kg_entities_hnsw
    ON kg_entities USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX idx_kg_entities_project ON kg_entities (project_id);

CREATE TABLE kg_edges (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    src_entity_id BIGINT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    dst_entity_id BIGINT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    stance TEXT NOT NULL CHECK (
        stance IN ('SUPPORTS', 'REFUTES', 'EXTENDS', 'USES_DATASET', 'OUTPERFORMS')
    ),
    child_chunk_id BIGINT NOT NULL REFERENCES child_chunks(id) ON DELETE CASCADE,
    confidence REAL DEFAULT 1.0
);

CREATE INDEX idx_kg_edges_project ON kg_edges (project_id);
CREATE INDEX idx_kg_edges_src ON kg_edges (src_entity_id);
CREATE INDEX idx_kg_edges_dst ON kg_edges (dst_entity_id);
CREATE INDEX idx_kg_edges_chunk ON kg_edges (child_chunk_id);

-- 6. Persistent Studio Sessions & Message History (all 6 modes)
CREATE TABLE chat_sessions (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New Session',
    mode TEXT NOT NULL DEFAULT 'chat'
        CHECK (mode IN ('chat', 'document', 'summary', 'qa_bank', 'test_paper', 'teach')),
    selected_doc_ids BIGINT[] DEFAULT NULL,
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_chat_sessions_project ON chat_sessions (project_id, updated_at DESC);

CREATE TABLE chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id BIGINT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    citations JSONB DEFAULT '[]'::jsonb,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_chat_messages_session ON chat_messages (session_id, created_at ASC);

-- 7. Socratic Tutor Mastery Tracking (Teach-Me Mode)
CREATE TABLE tutor_progress (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    session_id BIGINT REFERENCES chat_sessions(id) ON DELETE SET NULL,
    topic TEXT NOT NULL,
    question_text TEXT NOT NULL,
    mastery_level TEXT NOT NULL DEFAULT 'learning'
        CHECK (mastery_level IN ('not_started', 'learning', 'practicing', 'mastered')),
    attempts INT NOT NULL DEFAULT 0,
    hints_used INT NOT NULL DEFAULT 0,
    last_feedback TEXT DEFAULT '',
    updated_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE (project_id, topic, question_text)
);

CREATE INDEX idx_tutor_progress_project ON tutor_progress (project_id, mastery_level);
