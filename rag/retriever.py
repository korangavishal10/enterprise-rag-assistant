from langchain_chroma import Chroma

from embeddings.embedding import get_embedding_model


def get_retriever():

    vector_store = Chroma(
        persist_directory="chroma_db",
        embedding_function=get_embedding_model(),
    )

    return vector_store.as_retriever(
        search_kwargs={"k": 4}
    )