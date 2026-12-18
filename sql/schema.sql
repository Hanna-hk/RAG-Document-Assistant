create extension if not exists vector;

-- Core table storing document chunks, their metadata (source, page), and 384-dim embeddings.
-- add an HNSW index on `embedding` (vector_cosine_ops) when scaling up.
create table if not exists documents (
  id bigserial primary key,
  content text not null,
  metadata jsonb not null default '{}'::jsonb,
  embedding vector(384) not null
);

-- Drop legacy 3-argument signature to avoid function overloading conflicts.
drop function if exists match_documents(vector, float, int);

-- Retrieve top-k chunks exceeding a minimum cosine similarity threshold.
-- Uses `<=>` (cosine distance), converted to similarity via `1 - distance`.
-- Optional `filter_source` restricts search to a single document.
create or replace function match_documents(
  query_embedding vector(384),
  match_threshold float,
  match_count int,
  filter_source text default null
)
returns table (id bigint, content text, metadata jsonb, similarity float)
language sql stable
as $$
  select
    d.id,
    d.content,
    d.metadata,
    1 - (d.embedding <=> query_embedding) as similarity
  from documents d
  where
    (filter_source is null or d.metadata->>'source' = filter_source)
    and 1 - (d.embedding <=> query_embedding) > match_threshold
  order by d.embedding <=> query_embedding
  limit match_count;
$$;

-- Atomically replace all chunks for a given document source.
-- Uses a transaction-scoped advisory lock per source name to prevent concurrent
-- writes to the same file from leaving duplicate or partial chunks.
create or replace function replace_document(p_source text, p_rows jsonb)
returns void language plpgsql as $$
begin
  perform pg_advisory_xact_lock(hashtext(p_source));
  delete from documents where metadata->>'source' = p_source;
  insert into documents (content, metadata, embedding)
  select
    r->>'content',
    r->'metadata',
    (r->>'embedding')::vector
  from jsonb_array_elements(p_rows) as r;
end;
$$;

-- Return a sorted list of distinct document filenames currently indexed.
create or replace function list_sources()
returns table (source text) language sql stable as $$
  select distinct metadata->>'source'
  from documents
  order by 1;
$$;