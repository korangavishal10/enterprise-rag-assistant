from loaders.pdf_loader import load_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vectorstore.chroma_store import create_vector_store
from rag.chain import build_rag_chain


def build_pipeline(pdf_path, collection_name):

    documents = load_pdf(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    create_vector_store(
        chunks,
        collection_name,
    )

    return build_rag_chain(collection_name)