import streamlit as st

from rag.rag_pipeline import build_pipeline

# ----------------------------------------
# Page Configuration
# ----------------------------------------
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Enterprise RAG Assistant")
st.caption("Chat with your Resume using Gemini + LangChain + ChromaDB")

# ----------------------------------------
# Build RAG Pipeline
# ----------------------------------------
@st.cache_resource
def load_rag():
    return build_pipeline("data/myres.pdf")

rag_chain = load_rag()

# ----------------------------------------
# Initialize Chat History
# ----------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------------------
# Display Previous Messages
# ----------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ----------------------------------------
# Chat Input
# ----------------------------------------
question = st.chat_input("Ask me anything about the resume...")

if question:

    # Display user message
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            answer = rag_chain.invoke(question)

            st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )