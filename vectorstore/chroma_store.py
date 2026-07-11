from langchain_chroma import Chroma

from embeddings.embedding import get_embedding_model


DB_PATH = "chroma_db"


def create_vector_store(chunks, collection_name):

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
        persist_directory=DB_PATH,
        collection_name=collection_name,
    )

    return vector_store