-- Run in the Supabase SQL Editor before enabling VECTOR_STORE_BACKEND=pgvector.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;

create table if not exists public.rag_collections (
    id text primary key,
    owner_id uuid not null references auth.users(id) on delete cascade,
    embedding_model text not null,
    embedding_dimension integer not null check (embedding_dimension = 768),
    ready boolean not null default false,
    created_at timestamptz not null default now()
);
create index if not exists rag_collections_owner_idx on public.rag_collections(owner_id);

create table if not exists public.rag_documents (
    collection_id text not null references public.rag_collections(id) on delete cascade,
    id text not null,
    filename text not null,
    size_kb double precision not null default 0,
    created_at timestamptz not null default now(),
    primary key (collection_id, id)
);

create table if not exists public.rag_chunks (
    collection_id text not null,
    document_id text not null,
    chunk_index integer not null,
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    embedding extensions.vector(768) not null,
    primary key (collection_id, document_id, chunk_index),
    foreign key (collection_id, document_id)
        references public.rag_documents(collection_id, id) on delete cascade
);
create index if not exists rag_chunks_embedding_idx on public.rag_chunks
    using hnsw (embedding extensions.vector_cosine_ops);

alter table public.rag_collections enable row level security;
alter table public.rag_documents enable row level security;
alter table public.rag_chunks enable row level security;
revoke all on public.rag_collections, public.rag_documents, public.rag_chunks from public, anon, authenticated;
grant all on public.rag_collections, public.rag_documents, public.rag_chunks to service_role;

-- Replace one document and its chunks in a single transaction.
create or replace function public.rag_replace_document(
    p_collection_id text, p_owner_id uuid, p_document_id text,
    p_filename text, p_size_kb double precision, p_chunks jsonb
) returns void language plpgsql security invoker
set search_path = public, extensions, pg_temp as $$
begin
    perform 1 from public.rag_collections
        where id = p_collection_id and owner_id = p_owner_id for update;
    if not found then raise exception 'Collection not found'; end if;
    insert into public.rag_documents(collection_id, id, filename, size_kb)
        values (p_collection_id, p_document_id, p_filename, p_size_kb)
        on conflict (collection_id, id) do update
        set filename = excluded.filename, size_kb = excluded.size_kb;
    delete from public.rag_chunks where collection_id = p_collection_id and document_id = p_document_id;
    insert into public.rag_chunks(collection_id, document_id, chunk_index, content, metadata, embedding)
        select p_collection_id, p_document_id, (c->>'chunk_index')::integer,
            c->>'content', coalesce(c->'metadata', '{}'::jsonb), (c->>'embedding')::vector(768)
        from jsonb_array_elements(p_chunks) as c;
end;
$$;

create or replace function public.rag_match_chunks(
    p_collection_id text, p_owner_id uuid, p_query_embedding extensions.vector(768), p_limit integer
) returns table (document_id text, chunk_index integer, content text, metadata jsonb, similarity double precision)
language sql stable security invoker set search_path = public, extensions, pg_temp as $$
    select c.document_id, c.chunk_index, c.content, c.metadata,
        1 - (c.embedding <=> p_query_embedding) as similarity
    from public.rag_chunks c
    join public.rag_collections r on r.id = c.collection_id
    where c.collection_id = p_collection_id and r.owner_id = p_owner_id
    order by c.embedding <=> p_query_embedding
    limit least(greatest(p_limit, 1), 100);
$$;

revoke all on function public.rag_replace_document(text, uuid, text, text, double precision, jsonb) from public, anon, authenticated;
revoke all on function public.rag_match_chunks(text, uuid, extensions.vector, integer) from public, anon, authenticated;
grant execute on function public.rag_replace_document(text, uuid, text, text, double precision, jsonb) to service_role;
grant execute on function public.rag_match_chunks(text, uuid, extensions.vector, integer) to service_role;
