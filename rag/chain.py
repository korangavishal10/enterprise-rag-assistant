import math
import os

from dotenv import load_dotenv

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


# ==================================================
# CONFIG
# ==================================================
SMALL_DOCUMENT_TOKENS = 30000
BATCH_TARGET_TOKENS = 25000

# Rough estimate for English text:
# 1 token ~= 4 characters
CHARS_PER_TOKEN = 4


# ==================================================
# LLM
# ==================================================
def get_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
    )


# ==================================================
# TOKEN ESTIMATION
# ==================================================
def estimate_tokens(text):

    return max(
        1,
        len(text) // CHARS_PER_TOKEN,
    )


# ==================================================
# DOCUMENT QUESTION ANSWERING
# ==================================================
qa_prompt = ChatPromptTemplate.from_template(
    """
You are DocMind AI, an intelligent document assistant.

Answer the user's question using ONLY the provided
document context.

Instructions:

- Give a clear and accurate answer.
- Use headings or bullet points when useful.
- Include important details from the document.
- Do not invent information.
- Do not use outside knowledge.
- Answer the exact question asked.
- Avoid unnecessary introductory sentences.

If the answer cannot be found in the provided context,
reply exactly:

"I don't know based on the provided document."

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}
"""
)


def answer_question(
    question,
    documents,
):

    llm = get_llm()

    context = "\n\n".join(
        (
            f"[Page "
            f"{document.metadata.get('page', 0) + 1}]\n"
            f"{document.page_content}"
        )
        for document in documents
    )

    chain = (
        qa_prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )


# ==================================================
# SMALL DOCUMENT SUMMARY PROMPT
# ==================================================
summary_prompt = ChatPromptTemplate.from_template(
    """
You are DocMind AI, an intelligent document analysis
assistant.

Analyze the COMPLETE document provided below.

Create a comprehensive and accurate summary of the
entire document.

The summary must represent the WHOLE document and must
not focus only on one section.

Structure the response as:

# Document Overview

# Main Topics Covered

# Important Concepts

# Key Technical Details

# Important Examples or Applications

# Final Takeaways

Instructions:

- Use clear headings.
- Use bullet points where appropriate.
- Preserve important technical information.
- Combine repeated information.
- Do not add outside information.
- Do not mention chunks, excerpts, or retrieved context.

COMPLETE DOCUMENT:

{document}
"""
)


# ==================================================
# BATCH SUMMARY PROMPT
# ==================================================
batch_summary_prompt = ChatPromptTemplate.from_template(
    """
You are DocMind AI analyzing one sequential section
of a larger document.

Create a dense and accurate summary of this document
section.

Preserve:

- Main topics
- Important concepts
- Definitions
- Technical details
- Commands
- Formulas
- Methods
- Important examples
- Important relationships between topics

Instructions:

- Do not add outside information.
- Do not include unnecessary introductions.
- Do not mention retrieval.
- Preserve information that may be important when
  creating the final complete document summary.

DOCUMENT SECTION:

{text}
"""
)


# ==================================================
# FINAL DOCUMENT SUMMARY PROMPT
# ==================================================
final_summary_prompt = ChatPromptTemplate.from_template(
    """
You are DocMind AI.

The information below represents sequential parts of
one complete document.

Create one comprehensive and accurate summary of the
ENTIRE document.

Combine overlapping information while preserving
important concepts and technical details.

Structure the response as:

# Document Overview

# Main Topics Covered

# Important Concepts

# Key Technical Details

# Important Examples or Applications

# Final Takeaways

IMPORTANT:

Do not mention:

- batches
- chunks
- excerpts
- retrieved context
- section summaries
- sampled content

Speak naturally as if you analyzed the complete
document directly.

Do not add outside information.

DOCUMENT INFORMATION:

{summaries}
"""
)


# ==================================================
# CREATE TOKEN-AWARE BATCHES
# ==================================================
def create_summary_batches(chunks):

    batches = []

    current_batch = []

    current_tokens = 0

    for document in chunks:

        chunk_tokens = estimate_tokens(
            document.page_content
        )

        if (
            current_batch
            and current_tokens + chunk_tokens
            > BATCH_TARGET_TOKENS
        ):

            batches.append(
                current_batch
            )

            current_batch = []

            current_tokens = 0

        current_batch.append(
            document
        )

        current_tokens += chunk_tokens

    if current_batch:

        batches.append(
            current_batch
        )

    return batches


# ==================================================
# ADAPTIVE DOCUMENT SUMMARIZATION
# ==================================================
def summarize_document(chunks):

    llm = get_llm()

    full_text = "\n\n".join(
        document.page_content
        for document in chunks
    )

    estimated_tokens = estimate_tokens(
        full_text
    )

    print(
        "\n"
        "========== SUMMARY ANALYSIS =========="
    )

    print(
        f"Chunks: {len(chunks)}"
    )

    print(
        f"Characters: {len(full_text)}"
    )

    print(
        f"Estimated tokens: "
        f"{estimated_tokens}"
    )


    # ==============================================
    # SMALL DOCUMENT
    # ==============================================
    if (
        estimated_tokens
        <= SMALL_DOCUMENT_TOKENS
    ):

        print(
            "Summary Strategy: SINGLE CALL"
        )

        print(
            "Estimated API calls: 1"
        )

        chain = (
            summary_prompt
            | llm
            | StrOutputParser()
        )

        return chain.invoke(
            {
                "document": full_text,
            }
        )


    # ==============================================
    # LARGE DOCUMENT
    # ==============================================
    batches = create_summary_batches(
        chunks
    )

    estimated_calls = (
        len(batches) + 1
    )

    print(
        "Summary Strategy: HIERARCHICAL"
    )

    print(
        f"Created summary batches: "
        f"{len(batches)}"
    )

    print(
        f"Estimated API calls: "
        f"{estimated_calls}"
    )

    batch_chain = (
        batch_summary_prompt
        | llm
        | StrOutputParser()
    )

    final_chain = (
        final_summary_prompt
        | llm
        | StrOutputParser()
    )

    summaries = []

    for batch_number, batch in enumerate(
        batches,
        start=1,
    ):

        batch_text = "\n\n".join(
            document.page_content
            for document in batch
        )

        batch_tokens = estimate_tokens(
            batch_text
        )

        print(
            f"Summarizing batch "
            f"{batch_number}/"
            f"{len(batches)} "
            f"(~{batch_tokens} tokens)"
        )

        summary = batch_chain.invoke(
            {
                "text": batch_text,
            }
        )

        summaries.append(
            summary
        )

    combined_summaries = "\n\n".join(
        (
            f"DOCUMENT SECTION "
            f"{index}\n"
            f"{summary}"
        )
        for index, summary in enumerate(
            summaries,
            start=1,
        )
    )

    final_tokens = estimate_tokens(
        combined_summaries
    )

    print(
        f"Combined summary tokens: "
        f"~{final_tokens}"
    )

    print(
        "Generating final document summary"
    )

    return final_chain.invoke(
        {
            "summaries": combined_summaries,
        }
    )


# ==================================================
# DOCUMENT OVERVIEW PROMPT
# ==================================================
overview_prompt = ChatPromptTemplate.from_template(
    """
You are DocMind AI.

Analyze representative content from a complete
document.

Give the user a high-level understanding of the
document.

Identify:

# Document Purpose

# Main Topics Covered

# Major Sections

# Key Concepts

# Who This Document Is Useful For

Instructions:

- Keep the answer broad and structured.
- Cover the major areas of the document.
- Do not create a detailed full-document summary.
- Do not add outside information.

Do not mention:

- excerpts
- chunks
- samples
- retrieved context
- representative sections

Speak naturally as a document assistant.

DOCUMENT CONTENT:

{document}
"""
)


# ==================================================
# GENERATE DOCUMENT OVERVIEW
# ==================================================
def generate_overview(chunks):

    llm = get_llm()

    total_chunks = len(chunks)

    print(
        f"Generating overview from "
        f"{total_chunks} chunks"
    )

    max_samples = 20

    if total_chunks <= max_samples:

        selected_chunks = chunks

    else:

        step = math.ceil(
            total_chunks / max_samples
        )

        selected_chunks = chunks[
            ::step
        ][:max_samples]

    overview_text = "\n\n".join(
        (
            f"[Page "
            f"{document.metadata.get('page', 0) + 1}]\n"
            f"{document.page_content}"
        )
        for document in selected_chunks
    )

    print(
        f"Overview using "
        f"{len(selected_chunks)} chunks"
    )

    chain = (
        overview_prompt
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(
        {
            "document": overview_text,
        }
    )

    return answer, selected_chunks