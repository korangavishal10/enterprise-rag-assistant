import hashlib
import tempfile

import streamlit as st

from rag.rag_pipeline import build_pipeline


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Enterprise RAG Assistant")
st.caption(
    "Upload a PDF and chat with your document using "
    "Gemini + LangChain + ChromaDB"
)


# --------------------------------------------------
# Session State
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "file_name" not in st.session_state:
    st.session_state.file_name = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None


# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:

    st.header("📄 Document")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
    )

    # --------------------------------------------------
    # Process Uploaded PDF
    # --------------------------------------------------
    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        # Process only when a different PDF is uploaded
        if st.session_state.file_hash != file_hash:

            with st.spinner("Processing document..."):

                # Save uploaded PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf",
                ) as temp_file:

                    temp_file.write(file_bytes)

                    temp_path = temp_file.name

                # Unique Chroma collection
                collection_name = (
                    f"doc_{file_hash[:16]}"
                )

                # Build RAG Pipeline
                st.session_state.rag_chain = build_pipeline(
                    temp_path,
                    collection_name,
                )

                # Save document information
                st.session_state.file_name = (
                    uploaded_file.name
                )

                st.session_state.file_hash = file_hash

                # Clear previous document chat
                st.session_state.messages = []

            st.success(
                "✅ Document processed successfully!"
            )

    st.divider()

    # --------------------------------------------------
    # Clear Chat
    # --------------------------------------------------
    if st.button(
        "🗑 Clear Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()

    # --------------------------------------------------
    # About
    # --------------------------------------------------
    st.divider()

    st.subheader("ℹ️ About")

    st.write(
        """
        Enterprise RAG Assistant uses:

        - Google Gemini
        - LangChain
        - ChromaDB
        - Streamlit
        - Gemini Embeddings
        """
    )


# --------------------------------------------------
# No Document Uploaded
# --------------------------------------------------
if st.session_state.rag_chain is None:

    st.info(
        "👈 Upload a PDF from the sidebar to start chatting."
    )

    st.stop()


# --------------------------------------------------
# Active Document
# --------------------------------------------------
st.success(
    f"📄 Active Document: "
    f"{st.session_state.file_name}"
)


# --------------------------------------------------
# Display Chat History
# --------------------------------------------------
for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# --------------------------------------------------
# Chat Input
# --------------------------------------------------
question = st.chat_input(
    "Ask anything about your document..."
)


# --------------------------------------------------
# Generate Answer
# --------------------------------------------------
if question:

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer = (
                    st.session_state
                    .rag_chain
                    .invoke(question)
                )

            except Exception as error:

                answer = (
                    f"❌ Error generating response: "
                    f"{error}"
                )

        st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )