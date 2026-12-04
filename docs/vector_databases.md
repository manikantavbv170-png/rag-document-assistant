# Vector Databases

A vector database stores embeddings, which are lists of numbers that represent the meaning of a piece of text. Each stored vector is usually paired with metadata such as the source document, page number, or date. The database lets an application find the stored vectors closest to a query vector.

Searching every vector for each query is slow on large collections. Approximate nearest neighbor search trades a small loss in accuracy for much faster lookups. Common index types include HNSW graphs and inverted file indexes. Libraries such as FAISS and databases such as Pinecone, Weaviate, Milvus, and Qdrant provide these indexes.

Metadata filtering combines vector search with conditions on fields. For example, a query can ask for the most similar passages from documents written after 2024. This is important for access control, because a user should only retrieve passages they are allowed to read.

Keyword search is still useful. Hybrid search combines vector similarity with keyword matching, which helps when a query contains exact names, codes, or rare terms that embeddings may not capture well.
