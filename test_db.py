from langchain_chroma import Chroma
from embeddings.embedding import get_embedding_model

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=get_embedding_model(),
)

print("Collection count:", db._collection.count())
