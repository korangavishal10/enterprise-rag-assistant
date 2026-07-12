import math
import re

from loaders.pdf_loader import load_pdf

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from vectorstore.chroma_store import (
    create_vector_store,
)

from rag.cache import (
    load_cache,
    save_cache,
)

from rag.chain import (
    answer_question,
    generate_overview,
    summarize_document,
)


# ==================================================
# SMART QUERY ROUTER
# ==================================================
def detect_intent(question):

    query = question.lower().strip()


    # ==============================================
    # SUMMARY
    # ==============================================
    summary_patterns = [
        r"\bsummarize\b",
        r"\bsummarise\b",
        r"\bsummary\b",
        r"full summary",
        r"detailed summary",
        r"summarize this document",
        r"summarize the document",
        r"summarize this pdf",
        r"summarize the pdf",
        r"summarize this file",
        r"entire document summary",
        r"whole document summary",
        r"complete summary",
    ]

    for pattern in summary_patterns:

        if re.search(
            pattern,
            query,
        ):

            return "summary"


    # ==============================================
    # OVERVIEW
    # ==============================================
    overview_patterns = [
        r"\boverview\b",
        r"what is this document about",
        r"what is this pdf about",
        r"what is this file about",
        r"what does this document contain",
        r"what does this pdf contain",
        r"what topics are covered",
        r"topics covered",
        r"main topics",
        r"major topics",
        r"document structure",
        r"contents of this document",
        r"tell me about this document",
        r"briefly describe this document",
    ]

    for pattern in overview_patterns:

        if re.search(
            pattern,
            query,
        ):

            return "overview"


    # ==============================================
    # DEFAULT
    # ==============================================
    return "document_qa"


# ==================================================
# SELECT OVERVIEW DOCUMENTS
# ==================================================
def select_overview_documents(
    chunks,
):

    max_samples = 20

    total_chunks = len(chunks)

    if total_chunks <= max_samples:

        return chunks

    step = math.ceil(
        total_chunks / max_samples
    )

    return chunks[
        ::step
    ][:max_samples]


# ==================================================
# INTENT-AWARE RAG
# ==================================================
class IntentAwareRAG:

    def __init__(
        self,
        chunks,
        vector_store,
        collection_name,
    ):

        self.chunks = chunks

        self.collection_name = (
            collection_name
        )


        # ==========================================
        # LOAD PERSISTENT CACHE
        # ==========================================
        self.cache_data = load_cache(
            collection_name
        )


        # ==========================================
        # RETRIEVER
        # ==========================================
        self.retriever = (
            vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 6,
                    "fetch_k": 15,
                },
            )
        )

        print(
            f"Cache loaded for: "
            f"{collection_name}"
        )


    # ==============================================
    # INVOKE
    # ==============================================
    def invoke(self, question):

        intent = detect_intent(
            question
        )

        print(
            "\n"
            "================================"
        )

        print(
            f"User Query: {question}"
        )

        print(
            f"Detected Intent: "
            f"{intent.upper()}"
        )

        print(
            "================================"
        )


        # ==========================================
        # SUMMARY ROUTE
        # ==========================================
        if intent == "summary":

            print(
                "Routing → Document Summarizer"
            )

            cached_summary = (
                self.cache_data.get(
                    "summary"
                )
            )

            if cached_summary:

                print(
                    "Persistent summary cache: HIT"
                )

                answer = cached_summary

            else:

                print(
                    "Persistent summary cache: MISS"
                )

                answer = summarize_document(
                    self.chunks
                )

                self.cache_data[
                    "summary"
                ] = answer

                save_cache(
                    self.collection_name,
                    self.cache_data,
                )

                print(
                    "Summary saved to disk cache"
                )


            return {
                "answer": answer,
                "documents": self.chunks,
                "intent": intent,
            }


        # ==========================================
        # OVERVIEW ROUTE
        # ==========================================
        if intent == "overview":

            print(
                "Routing → Document Overview"
            )

            overview_documents = (
                select_overview_documents(
                    self.chunks
                )
            )

            cached_overview = (
                self.cache_data.get(
                    "overview"
                )
            )

            if cached_overview:

                print(
                    "Persistent overview cache: HIT"
                )

                answer = cached_overview

            else:

                print(
                    "Persistent overview cache: MISS"
                )

                (
                    answer,
                    overview_documents,
                ) = generate_overview(
                    self.chunks
                )

                self.cache_data[
                    "overview"
                ] = answer

                save_cache(
                    self.collection_name,
                    self.cache_data,
                )

                print(
                    "Overview saved to disk cache"
                )


            return {
                "answer": answer,
                "documents": overview_documents,
                "intent": intent,
            }


        # ==========================================
        # DOCUMENT QA
        # ==========================================
        print(
            "Routing → Semantic Retriever"
        )

        documents = (
            self.retriever.invoke(
                question
            )
        )

        print(
            f"Retrieved "
            f"{len(documents)} chunks"
        )

        answer = answer_question(
            question,
            documents,
        )

        return {
            "answer": answer,
            "documents": documents,
            "intent": intent,
        }


# ==================================================
# BUILD PIPELINE
# ==================================================
def build_pipeline(
    pdf_path,
    collection_name,
):

    # ==============================================
    # LOAD PDF
    # ==============================================
    documents = load_pdf(
        pdf_path
    )

    print(
        f"Loaded {len(documents)} pages"
    )


    # ==============================================
    # SPLIT DOCUMENT
    # ==============================================
    text_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
    )

    chunks = (
        text_splitter.split_documents(
            documents
        )
    )

    print(
        f"Created {len(chunks)} chunks"
    )


    # ==============================================
    # VECTOR DATABASE
    # ==============================================
    vector_store = (
        create_vector_store(
            chunks,
            collection_name,
        )
    )

    print(
        "Vector DB Ready"
    )


    # ==============================================
    # BUILD PIPELINE
    # ==============================================
    return IntentAwareRAG(
        chunks,
        vector_store,
        collection_name,
    )