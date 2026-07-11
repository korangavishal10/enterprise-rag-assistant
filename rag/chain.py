import os

from dotenv import load_dotenv

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
)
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
        return "\n\n".join(
            doc.page_content for doc in docs
        )

    retrieval_chain = RunnableParallel(
        {
            "documents": retriever,
            "input": RunnablePassthrough(),
        }
    )

    chain = retrieval_chain | RunnablePassthrough.assign(
        answer=(
            {
                "context": lambda x: format_docs(
                    x["documents"]
                ),
                "input": lambda x: x["input"],
            }
            | prompt
            | llm
            | StrOutputParser()
        )
    )

    return chain