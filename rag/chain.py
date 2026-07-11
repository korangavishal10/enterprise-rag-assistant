import os

from dotenv import load_dotenv

from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from rag.prompt import prompt
from rag.retriever import get_retriever

load_dotenv()


def build_rag_chain(collection_name):

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
    )

    retriever = get_retriever(collection_name)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "input": lambda x: x,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain