# Retrieval-Augmented Generation

Retrieval-augmented generation, or RAG, is a pattern where a language model answers a question using passages fetched from an external knowledge source. Instead of relying only on what the model learned during training, the system first searches a document collection for text relevant to the question, then passes that text to the model as context.

RAG is useful when the knowledge changes often, when answers must be traceable, or when the source material is private. Because the model is told to answer from the retrieved context, the answer can be checked against the passages it used.

Documents are usually split into chunks before indexing. Chunks of about 100 to 200 words work well for many collections. Overlapping chunks help keep a sentence that spans a boundary available in full. Each chunk keeps the name of its source document so the answer can cite it.

Good RAG systems cite their sources. A citation such as [1] lets a reader open the original passage and verify the claim. When no retrieved passage answers the question, the system should say it does not know rather than guess.
