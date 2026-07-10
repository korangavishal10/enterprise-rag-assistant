from rag.chain import build_rag_chain

chain = build_rag_chain()

answer = chain.invoke(
    "What programming languages does Vishal know?"
)

print("\n")
print("=" * 80)
print(answer)
print("=" * 80)
