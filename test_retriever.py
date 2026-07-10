from rag.retriever import get_retriever

retriever = get_retriever()

docs = retriever.invoke("What are Vishal's technical skills?")

print(f"Retrieved {len(docs)} documents\n")

for i, doc in enumerate(docs):
    print("=" * 80)
    print(f"Document {i+1}")
    print("=" * 80)
    print(doc.page_content)