from langchain_chroma import Chroma

from embeddings.embedding import get_embedding_model


DB_PATH = "chroma_db"


def get_retriever(collection_name):

    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=get_embedding_model(),
        collection_name=collection_name,
    )

    return vector_store.as_retriever(
        search_kwargs={"k": 4}
    )