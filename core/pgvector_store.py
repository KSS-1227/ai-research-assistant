"""Private Supabase pgvector storage for research collections."""

import math
from typing import Any


class PgvectorStore:
    """Use only with a server-side Supabase service-role client.

    Every operation is scoped to the user verified by the API. The database
    tables and RPCs are not accessible to the anon or authenticated roles.
    """

    dimension = 768

    def __init__(self, client: Any, embedding_model: str):
        self.client = client
        self.embedding_model = embedding_model

    def get_collection(self, collection_id: str, owner_id: str):
        rows = self.client.table("rag_collections").select("*").eq(
            "id", collection_id
        ).eq("owner_id", owner_id).limit(1).execute().data
        return rows[0] if rows else None

    def ensure_collection(self, collection_id: str, owner_id: str):
        row = self.get_collection(collection_id, owner_id)
        if row is None:
            row = self.client.table("rag_collections").insert({
                "id": collection_id, "owner_id": owner_id,
                "embedding_model": self.embedding_model,
                "embedding_dimension": self.dimension,
            }).execute().data[0]
        self.check_model(row)
        return row

    def check_model(self, collection: dict):
        if (collection["embedding_model"] != self.embedding_model
                or collection["embedding_dimension"] != self.dimension):
            raise ValueError("Collection uses a different embedding model; reindex it before use")

    def _vector(self, vector):
        if (len(vector) != self.dimension or not all(math.isfinite(v) for v in vector)
                or not any(vector)):
            raise ValueError(f"Expected a nonzero {self.dimension}-dimensional embedding")
        return vector

    def save_document(self, collection_id, owner_id, document_id, filename, size_kb, chunks, vectors):
        if len(chunks) != len(vectors) or not chunks:
            raise ValueError("Document chunks and embeddings must be nonempty and aligned")
        payload = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            # Local paths are transient and should never be persisted.
            metadata = {k: chunk.metadata[k] for k in (
                "source_file", "original_filename", "file_type", "page", "heading",
                "chunk_id", "chunk_index", "total_chunks"
            ) if k in chunk.metadata}
            metadata["source"] = filename
            payload.append({"chunk_index": index, "content": chunk.page_content,
                            "metadata": metadata, "embedding": self._vector(vector)})
        self.client.rpc("rag_replace_document", {
            "p_collection_id": collection_id, "p_owner_id": owner_id,
            "p_document_id": document_id, "p_filename": filename,
            "p_size_kb": size_kb, "p_chunks": payload,
        }).execute()

    def search(self, collection_id, owner_id, vector, limit):
        vector = self._vector(vector)
        return self.client.rpc("rag_match_chunks", {
            "p_collection_id": collection_id, "p_owner_id": owner_id,
            "p_query_embedding": "[" + ",".join(str(v) for v in vector) + "]",
            "p_limit": min(max(limit, 1), 100),
        }).execute().data or []

    def list_collections(self, owner_id):
        return self.client.table("rag_collections").select("id,created_at,embedding_model,embedding_dimension").eq(
            "owner_id", owner_id
        ).eq("ready", True).order("created_at", desc=True).execute().data or []

    def mark_ready(self, collection_id, owner_id):
        self.client.table("rag_collections").update({"ready": True}).eq(
            "id", collection_id
        ).eq("owner_id", owner_id).execute()

    def delete_collection(self, collection_id, owner_id):
        rows = self.client.table("rag_collections").delete().eq(
            "id", collection_id
        ).eq("owner_id", owner_id).execute().data
        return bool(rows)

    def load_collection(self, collection_id, owner_id):
        collection = self.get_collection(collection_id, owner_id)
        if not collection or not collection["ready"]:
            return None
        self.check_model(collection)
        documents = self._pages("rag_documents", "id,filename,size_kb,created_at", collection_id, ("id",))
        chunks = self._pages("rag_chunks", "document_id,chunk_index,content,metadata", collection_id,
                             ("document_id", "chunk_index"))
        return documents, chunks

    def _pages(self, table, columns, collection_id, order_columns):
        rows = []
        while True:
            query = self.client.table(table).select(columns).eq("collection_id", collection_id)
            for column in order_columns:
                query = query.order(column)
            page = query.range(len(rows), len(rows) + 999).execute().data or []
            rows.extend(page)
            if len(page) < 1000:
                return rows

    def delete_document(self, collection_id, owner_id, document_id):
        if not self.get_collection(collection_id, owner_id):
            return False
        rows = self.client.table("rag_documents").delete().eq(
            "collection_id", collection_id
        ).eq("id", document_id).execute().data
        return bool(rows)
