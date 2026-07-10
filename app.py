from loaders.pdf_loader import load_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vectorstore.chroma_store import create_vector_store
from rag.chain import build_rag_chain

# ------------------------------------
# Load PDF
# ------------------------------------
documents = load_pdf("data/myres.pdf")

# ------------------------------------
# Split Documents
# ------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=200,
)

chunks = text_splitter.split_documents(documents)

print(f"Loaded {len(documents)} pages")
print(f"Created {len(chunks)} chunks")

# ------------------------------------
# Create Vector DB
# ------------------------------------
create_vector_store(chunks)

print("Vector DB Ready!")

# ------------------------------------
# Build RAG Chain
# ------------------------------------
rag_chain = build_rag_chain()

# ------------------------------------
# Chat Loop
# ------------------------------------
while True:

    question = input("\nAsk a question (type 'exit' to quit): ")

    if question.lower() == "exit":
        break

    answer = rag_chain.invoke(question)

    print("\n")
    print("=" * 80)
    print(answer)
    print("=" * 80)