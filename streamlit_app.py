import hashlib
import tempfile

import streamlit as st

from rag.rag_pipeline import build_pipeline


# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="DocMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# CUSTOM CSS
# ==================================================
st.markdown(
    """
<style>

/* =================================================
   APP
================================================= */

html,
body,
[data-testid="stAppViewContainer"],
.stApp {
    background:
        radial-gradient(
            circle at 85% 15%,
            rgba(0, 174, 255, 0.10),
            transparent 30%
        ),
        radial-gradient(
            circle at 25% 5%,
            rgba(139, 92, 246, 0.14),
            transparent 30%
        ),
        #050814 !important;

    color: #f8fafc !important;
}

[data-testid="stHeader"] {
    background: #050814 !important;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}


/* =================================================
   SIDEBAR
================================================= */

[data-testid="stSidebar"] {
    background: #080d1b !important;
    border-right: 1px solid rgba(139, 92, 246, 0.22);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.8rem;
}

[data-testid="stSidebar"] hr {
    margin: 0.8rem 0 !important;
    border-color: rgba(148, 163, 184, 0.15) !important;
}

.sidebar-brand {
    font-size: 25px;
    font-weight: 800;
    margin: 0;
}

.sidebar-brand span {
    background: linear-gradient(
        90deg,
        #a855f7,
        #22d3ee
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sidebar-subtitle {
    color: #94a3b8;
    font-size: 13px;
    margin-top: 3px;
    margin-bottom: 5px;
}

.sidebar-section-title {
    color: #f8fafc;
    font-size: 16px;
    font-weight: 700;
    margin: 4px 0 8px 0;
}


/* =================================================
   AI STACK
================================================= */

.ai-stack-title {
    color: #a855f7;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 10px;
}

.ai-stack {
    display: flex;
    flex-direction: column;
    gap: 9px;
}

.ai-item {
    display: flex;
    align-items: center;
    gap: 10px;
}

.ai-icon {
    width: 31px;
    height: 31px;

    display: flex;
    align-items: center;
    justify-content: center;

    background: rgba(139, 92, 246, 0.12);

    border: 1px solid rgba(139, 92, 246, 0.18);

    border-radius: 8px;

    font-size: 15px;

    flex-shrink: 0;
}

.ai-info {
    line-height: 1.15;
}

.ai-name {
    color: #f8fafc;
    font-size: 12px;
    font-weight: 650;
}

.ai-value {
    color: #94a3b8;
    font-size: 11px;
    margin-top: 3px;
}


/* =================================================
   HERO
================================================= */

.hero {
    padding: 15px 0 12px 0;
}

.app-title {
    font-size: 54px;
    font-weight: 850;
    letter-spacing: -2px;

    background: linear-gradient(
        90deg,
        #c026d3,
        #8b5cf6,
        #22d3ee
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    margin: 0;
}

.app-subtitle {
    color: #a8b3cf;
    font-size: 17px;
    margin-top: 7px;
}


/* =================================================
   INFO BANNER
================================================= */

.info-banner {
    padding: 17px 21px;

    background: linear-gradient(
        90deg,
        rgba(76, 29, 149, 0.24),
        rgba(30, 64, 175, 0.14)
    );

    border: 1px solid rgba(139, 92, 246, 0.4);

    border-radius: 12px;

    color: #cbd5e1;

    margin: 20px 0 35px 0;
}

.info-banner span {
    color: #22d3ee;
    font-weight: 700;
}


/* =================================================
   FEATURE CARDS
================================================= */

.feature-card {
    height: 250px;

    padding: 25px;

    background: linear-gradient(
        145deg,
        rgba(15, 23, 42, 0.96),
        rgba(8, 13, 27, 0.96)
    );

    border: 1px solid rgba(148, 163, 184, 0.18);

    border-radius: 17px;

    box-sizing: border-box;

    box-shadow:
        0 15px 40px rgba(0, 0, 0, 0.20);

    transition:
        transform 0.25s ease,
        border-color 0.25s ease,
        box-shadow 0.25s ease;
}

.feature-card:hover {
    transform: translateY(-5px);

    border-color: rgba(139, 92, 246, 0.7);

    box-shadow:
        0 18px 50px rgba(124, 58, 237, 0.18);
}

.feature-icon {
    width: 56px;
    height: 56px;

    display: flex;
    align-items: center;
    justify-content: center;

    font-size: 27px;

    border-radius: 50%;

    background: radial-gradient(
        circle,
        rgba(59, 130, 246, 0.25),
        rgba(124, 58, 237, 0.14)
    );

    border: 1px solid rgba(139, 92, 246, 0.65);

    box-shadow:
        0 0 25px rgba(124, 58, 237, 0.22);

    margin-bottom: 22px;
}

.feature-title {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 12px;
}

.feature-text {
    color: #a8b3cf;
    font-size: 15px;
    line-height: 1.55;
}


/* =================================================
   DOCUMENT CARD
================================================= */

.document-card {
    padding: 13px;

    background: rgba(30, 41, 59, 0.65);

    border: 1px solid rgba(139, 92, 246, 0.40);

    border-left: 3px solid #a855f7;

    border-radius: 10px;

    margin: 10px 0;
}

.document-name {
    color: #f8fafc;
    font-size: 13px;
    font-weight: 650;
}

.document-status {
    color: #22c55e;
    font-size: 11px;
    margin-top: 5px;
}


/* =================================================
   BUTTON
================================================= */

.stButton > button {
    width: 100%;

    border-radius: 9px !important;

    border: 1px solid rgba(139, 92, 246, 0.5) !important;

    background: linear-gradient(
        90deg,
        #9333ea,
        #2563eb
    ) !important;

    color: white !important;

    font-weight: 600 !important;

    transition: 0.25s ease !important;
}

.stButton > button:hover {
    transform: translateY(-2px);

    border-color: #22d3ee !important;

    box-shadow:
        0 8px 28px rgba(124, 58, 237, 0.40);
}


/* =================================================
   FILE UPLOADER
================================================= */

[data-testid="stFileUploaderDropzone"] {
    background: rgba(10, 15, 30, 0.85) !important;

    border: 1px dashed rgba(139, 92, 246, 0.60) !important;

    border-radius: 11px !important;
}


/* =================================================
   CHAT
================================================= */

[data-testid="stChatMessage"] {
    background: rgba(15, 23, 42, 0.72);

    border: 1px solid rgba(148, 163, 184, 0.13);

    border-radius: 16px;

    padding: 12px;

    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    background: rgba(15, 23, 42, 0.96) !important;

    border: 1px solid rgba(139, 92, 246, 0.35) !important;

    border-radius: 14px !important;
}


/* =================================================
   SOURCES
================================================= */

[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.75);

    border: 1px solid rgba(34, 211, 238, 0.22);

    border-radius: 10px;
}


/* =================================================
   FOOTER
================================================= */

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    margin-top: 50px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# SESSION STATE
# ==================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "file_name" not in st.session_state:
    st.session_state.file_name = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None


# ==================================================
# SIDEBAR
# ==================================================
with st.sidebar:

    st.markdown(
        (
            '<div class="sidebar-brand">'
            '🧠 DocMind <span>AI</span>'
            '</div>'
            '<div class="sidebar-subtitle">'
            'Enterprise Document Intelligence'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        (
            '<div class="sidebar-section-title">'
            '📄 Document'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        help="Upload a PDF to begin document analysis.",
    )

    # ==============================================
    # PROCESS PDF
    # ==============================================
    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if st.session_state.file_hash != file_hash:

            try:

                with st.spinner(
                    "Analyzing document..."
                ):

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf",
                    ) as temp_file:

                        temp_file.write(
                            file_bytes
                        )

                        temp_path = (
                            temp_file.name
                        )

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
                    "Document Ready — Ready to chat"
                )

            except Exception as error:

                st.error(
                    "Unable to process the document."
                )

                print(
                    f"Document Processing Error: {error}"
                )

    # ==============================================
    # ACTIVE DOCUMENT
    # ==============================================
    if st.session_state.file_name:

        st.markdown(
            (
                '<div class="document-card">'
                '<div class="document-name">'
                f'📄 {st.session_state.file_name}'
                '</div>'
                '<div class="document-status">'
                '● Active & Ready'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    # ==============================================
    # CLEAR CHAT
    # ==============================================
    if st.button(
        "🗑 Clear Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    # ==============================================
    # AI STACK
    # ==============================================
    st.markdown(
        """
<div class="ai-stack-title">◇ AI STACK</div>

<div class="ai-stack">

<div class="ai-item">
<div class="ai-icon">🤖</div>
<div class="ai-info">
<div class="ai-name">LLM</div>
<div class="ai-value">Gemini 2.5 Flash</div>
</div>
</div>

<div class="ai-item">
<div class="ai-icon">🧠</div>
<div class="ai-info">
<div class="ai-name">Embeddings</div>
<div class="ai-value">Gemini Embeddings</div>
</div>
</div>

<div class="ai-item">
<div class="ai-icon">🔗</div>
<div class="ai-info">
<div class="ai-name">Framework</div>
<div class="ai-value">LangChain</div>
</div>
</div>

<div class="ai-item">
<div class="ai-icon">🗄️</div>
<div class="ai-info">
<div class="ai-name">Vector Database</div>
<div class="ai-value">ChromaDB</div>
</div>
</div>

</div>
""",
        unsafe_allow_html=True,
    )


# ==================================================
# HERO
# ==================================================
st.markdown(
    (
        '<div class="hero">'
        '<div class="app-title">'
        '🧠 DocMind AI'
        '</div>'
        '<div class="app-subtitle">'
        'Intelligent document analysis powered by '
        'Retrieval-Augmented Generation'
        '</div>'
        '</div>'
    ),
    unsafe_allow_html=True,
)


# ==================================================
# LANDING PAGE
# ==================================================
if st.session_state.rag_chain is None:

    st.markdown(
        (
            '<div class="info-banner">'
            '✨ <span>Upload a PDF</span> from the sidebar '
            'to begin your intelligent document journey.'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        "## What can DocMind do?"
    )

    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )

    with col1:

        st.markdown(
            (
                '<div class="feature-card">'
                '<div class="feature-icon">🔍</div>'
                '<div class="feature-title">'
                'Semantic Search'
                '</div>'
                '<div class="feature-text">'
                'Find relevant information using meaning '
                'instead of keyword matching.'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            (
                '<div class="feature-card">'
                '<div class="feature-icon">💬</div>'
                '<div class="feature-title">'
                'Document Chat'
                '</div>'
                '<div class="feature-text">'
                'Ask natural language questions about your '
                'PDF and receive intelligent answers.'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    with col3:

        st.markdown(
            (
                '<div class="feature-card">'
                '<div class="feature-icon">📄</div>'
                '<div class="feature-title">'
                'Source Tracking'
                '</div>'
                '<div class="feature-text">'
                'View the source pages used to generate '
                'answers with greater transparency.'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        (
            '<div class="footer">'
            'Built with Gemini · LangChain · '
            'ChromaDB · Streamlit'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    st.stop()


# ==================================================
# ACTIVE DOCUMENT
# ==================================================
st.caption(
    f"Currently analyzing: "
    f"**{st.session_state.file_name}**"
)

st.divider()


# ==================================================
# CHAT HISTORY
# ==================================================
for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if message.get("sources"):

            with st.expander(
                "📄 View Sources"
            ):

                for source in message["sources"]:

                    st.markdown(
                        f"**📄 Page {source}**"
                    )


# ==================================================
# CHAT INPUT
# ==================================================
question = st.chat_input(
    "Ask a question about your document..."
)


# ==================================================
# GENERATE RESPONSE
# ==================================================
if question:

    # ==============================================
    # USER MESSAGE
    # ==============================================
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    # ==============================================
    # ASSISTANT MESSAGE
    # ==============================================
    with st.chat_message("assistant"):

        with st.spinner(
            "Analyzing document..."
        ):

            try:

                response = (
                    st.session_state
                    .rag_chain
                    .invoke(question)
                )

                answer = response["answer"]

                documents = response["documents"]

                pages = set()

                for document in documents:

                    page = document.metadata.get(
                        "page"
                    )

                    if page is not None:

                        pages.add(
                            page + 1
                        )

                sources = sorted(
                    pages
                )

            except Exception as error:

                error_message = str(
                    error
                )

                # ==================================
                # GEMINI QUOTA ERROR
                # ==================================
                if (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED"
                    in error_message
                    or "quota"
                    in error_message.lower()
                ):

                    answer = (
                        "⚠️ **Gemini API quota "
                        "temporarily exceeded.**\n\n"
                        "DocMind could not process this "
                        "request because the current Gemini "
                        "API quota has been reached.\n\n"
                        "Please wait and try again later."
                    )

                # ==================================
                # API KEY ERROR
                # ==================================
                elif (
                    "API_KEY"
                    in error_message.upper()
                    or "API KEY"
                    in error_message.upper()
                ):

                    answer = (
                        "🔑 **API configuration error.**\n\n"
                        "Please check the Gemini API key "
                        "configuration."
                    )

                # ==================================
                # GENERAL ERROR
                # ==================================
                else:

                    answer = (
                        "⚠️ **Something went wrong while "
                        "processing your request.**\n\n"
                        "Please try again."
                    )

                print(
                    f"DocMind Error: {error}"
                )

                sources = []


        # ==========================================
        # DISPLAY ANSWER
        # ==========================================
        st.markdown(
            answer
        )

        if sources:

            with st.expander(
                "📄 View Sources"
            ):

                for source in sources:

                    st.markdown(
                        f"**📄 Page {source}**"
                    )


    # ==============================================
    # SAVE ASSISTANT MESSAGE
    # ==============================================
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )


# ==================================================
# FOOTER
# ==================================================
st.markdown(
    (
        '<div class="footer">'
        'Built with Gemini · LangChain · '
        'ChromaDB · Streamlit'
        '</div>'
    ),
    unsafe_allow_html=True,
)