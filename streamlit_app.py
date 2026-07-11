import tempfile

import streamlit as st

from rag.rag_pipeline import build_pipeline


st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Enterprise RAG Assistant")
st.caption("Upload a PDF and chat with your document")


# ----------------------------------------
# Session State
# ----------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "file_name" not in st.session_state:
    st.session_state.file_name = None


# ----------------------------------------
# Sidebar
# ----------------------------------------
with st.sidebar:

    st.header("📄 Document")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
    )

    if uploaded_file is not None:

        if st.session_state.file_name != uploaded_file.name:

            with st.spinner("Processing document..."):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf",
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                st.session_state.rag_chain = build_pipeline(temp_path)
                st.session_state.file_name = uploaded_file.name
                st.session_state.messages = []

            st.success("Document processed successfully!")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ----------------------------------------
# Document Status
# ----------------------------------------
if st.session_state.rag_chain is None:

    st.info("👈 Upload a PDF from the sidebar to start chatting.")

    st.stop()


st.success(
    f"📄 Active Document: {st.session_state.file_name}"
)


# ----------------------------------------
# Chat History
# ----------------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ----------------------------------------
# Chat Input
# ----------------------------------------
question = st.chat_input(
    "Ask anything about your document..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):
            answer = st.session_state.rag_chain.invoke(question)

        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )