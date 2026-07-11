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

        if st.session_state.file_hash != file_hash:

            with st.spinner(
                "Processing document..."
            ):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf",
                ) as temp_file:

                    temp_file.write(file_bytes)

                    temp_path = temp_file.name

                collection_name = (
                    f"doc_{file_hash[:16]}"
                )

                st.session_state.rag_chain = (
                    build_pipeline(
                        temp_path,
                        collection_name,
                    )
                )

                st.session_state.file_name = (
                    uploaded_file.name
                )

                st.session_state.file_hash = (
                    file_hash
                )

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

    st.divider()

    # --------------------------------------------------
    # About
    # --------------------------------------------------
    st.subheader("ℹ️ About")

    st.markdown(
        """
        **Enterprise RAG Assistant**

        Built using:

        - Google Gemini
        - LangChain
        - ChromaDB
        - Streamlit
        - Gemini Embeddings
        """
    )


# --------------------------------------------------
# No Document
# --------------------------------------------------
if st.session_state.rag_chain is None:

    st.info(
        "👈 Upload a PDF from the sidebar "
        "to start chatting."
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

        # Display Sources
        if message.get("sources"):

            with st.expander("📄 Sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"📄 Page {source}"
                    )


# --------------------------------------------------
# Chat Input
# --------------------------------------------------
question = st.chat_input(
    "Ask anything about your document..."
)


# --------------------------------------------------
# Generate Response
# --------------------------------------------------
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

            try:

                response = (
                    st.session_state
                    .rag_chain
                    .invoke(question)
                )

                answer = response["answer"]

                documents = response["documents"]

                # --------------------------------------
                # Extract Source Pages
                # --------------------------------------
                pages = set()

                for document in documents:

                    page = document.metadata.get(
                        "page"
                    )

                    if page is not None:

                        pages.add(page + 1)

                sources = sorted(pages)

            except Exception as error:

                answer = (
                    f"❌ Error generating response: "
                    f"{error}"
                )

                sources = []

        st.markdown(answer)

        # ----------------------------------------------
        # Display Sources
        # ----------------------------------------------
        if sources:

            with st.expander("📄 Sources"):

                for source in sources:

                    st.markdown(
                        f"📄 Page {source}"
                    )

    # --------------------------------------------------
    # Save Assistant Message
    # --------------------------------------------------
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )