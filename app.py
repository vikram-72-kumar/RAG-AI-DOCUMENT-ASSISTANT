
import os
import uuid
import streamlit as st
import chromadb

from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

# ---------------- CONFIGURATION ----------------

load_dotenv()

st.set_page_config(
    page_title="RAG AI | Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 80% 0%,
            rgba(104, 70, 220, 0.15),
            transparent 35%
        ),
        #0b1020;
    color: #f8fafc;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101629;
    border-right: 1px solid #252d43;
}

[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

.hero {
    padding: 32px 0 25px 0;
}

.hero-label {
    color: #a78bfa;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin: 12px 0;
    letter-spacing: -1.5px;
}

.hero p {
    color: #9ca8c0;
    font-size: 15px;
    line-height: 1.7;
}

.feature-card {
    background: linear-gradient(
        135deg,
        rgba(124, 88, 245, 0.15),
        rgba(35, 45, 75, 0.30)
    );
    border: 1px solid rgba(167, 139, 250, 0.22);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 15px;
}

.feature-card h3 {
    color: #ffffff;
    font-size: 17px;
    margin-bottom: 8px;
}

.feature-card p {
    color: #9ca8c0;
    font-size: 13px;
    line-height: 1.7;
}

.stat-card {
    background: #141b2d;
    border: 1px solid #252e44;
    border-radius: 15px;
    padding: 18px;
    margin-bottom: 12px;
}

.stat-label {
    color: #8995ad;
    font-size: 12px;
}

.stat-value {
    color: #ffffff;
    font-size: 21px;
    font-weight: 700;
    margin-top: 7px;
}

.section-title {
    color: #e2e8f0;
    font-size: 15px;
    font-weight: 700;
    margin: 25px 0 12px;
}

div[data-testid="stChatMessage"] {
    background: rgba(22, 30, 49, 0.75);
    border: 1px solid #252e44;
    border-radius: 18px;
    padding: 15px;
    margin-bottom: 15px;
}

div[data-testid="stChatInput"] {
    background: #141b2d;
    border: 1px solid #343d55;
    border-radius: 18px;
}

div[data-testid="stChatInput"] textarea {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(
        135deg,
        #7c5cf5,
        #5b42cf
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 18px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(
        135deg,
        #9578ff,
        #7358e8
    );
    border: none;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #171f32;
    border: 1px dashed #46516c;
    border-radius: 15px;
    padding: 12px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

div[data-testid="stFileUploader"] button {
    color: #ffffff;
}

hr {
    border-color: #252e44;
}

.footer {
    text-align: center;
    color: #65718b;
    font-size: 12px;
    padding: 30px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_database():
    return chromadb.PersistentClient(
        path="./chroma_db"
    )


embedder = load_embedding_model()
db = load_database()


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "collection_name" not in st.session_state:
    st.session_state.collection_name = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0


# ---------------- PDF PROCESSING ----------------

def extract_pdf_text(pdf):

    reader = PdfReader(pdf)

    text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    return text


def split_text(text, chunk_size=400, overlap=50):

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(words), step):

        chunk = " ".join(
            words[i:i + chunk_size]
        )

        if chunk.strip():
            chunks.append(chunk)

    return chunks


def process_pdf(pdf):

    text = extract_pdf_text(pdf)

    if not text.strip():
        raise ValueError(
            "No readable text found in PDF."
        )

    chunks = split_text(text)

    collection_name = (
        "document_" + uuid.uuid4().hex[:12]
    )

    collection = db.create_collection(
        collection_name
    )

    embeddings = embedder.encode(
        chunks,
        show_progress_bar=False
    ).tolist()

    collection.add(
        ids=[
            f"chunk_{i}"
            for i in range(len(chunks))
        ],
        documents=chunks,
        embeddings=embeddings
    )

    return collection_name, len(chunks)


# ---------------- RAG QUESTION ANSWERING ----------------

def ask_question(question):

    if not st.session_state.collection_name:
        return "Please upload and process a PDF first."

    collection = db.get_collection(
        st.session_state.collection_name
    )

    query_embedding = embedder.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(4, collection.count())
    )

    documents = results.get("documents", [[]])[0]

    context = "\n\n".join(documents)

    if not context.strip():
        return "I could not find relevant information."

    client = Groq(
        api_key=API_KEY
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": """
You are a helpful AI document assistant.

Answer questions using the provided document context.

Explain answers in simple and clear language.

If the answer is not present in the context,
say that the information was not found
in the uploaded document.

Do not invent facts.
"""
            },
            {
                "role": "user",
                "content": f"""
DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}
"""
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("""
    <div style="padding: 5px 0 20px 0;">

        <div style="
            font-size: 28px;
            font-weight: 800;
            color: white;
        ">
            ✦ RAG<span style="color:#a78bfa">AI</span>
        </div>

        <div style="
            color:#8995ad;
            font-size:12px;
            margin-top:5px;
        ">
            INTELLIGENT DOCUMENT ASSISTANT
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📂 Your document</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    if uploaded_file:

        st.caption(
            f"Selected: {uploaded_file.name}"
        )

        if st.button(
            "✨ Process Document",
            use_container_width=True
        ):

            with st.spinner(
                "Reading and processing document..."
            ):

                try:

                    collection_name, count = process_pdf(
                        uploaded_file
                    )

                    st.session_state.collection_name = (
                        collection_name
                    )

                    st.session_state.document_name = (
                        uploaded_file.name
                    )

                    st.session_state.chunks_count = count

                    st.session_state.messages = []

                    st.success(
                        "Document processed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Processing failed: {e}"
                    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📊 Document status</div>',
        unsafe_allow_html=True
    )

    if st.session_state.document_name:

        st.markdown(
            f"""
            <div class="stat-card">

                <div class="stat-label">
                    CURRENT DOCUMENT
                </div>

                <div style="
                    color:white;
                    font-size:14px;
                    font-weight:600;
                    margin-top:8px;
                    word-break:break-word;
                ">
                    📄 {st.session_state.document_name}
                </div>

                <div style="
                    color:#a78bfa;
                    font-size:12px;
                    margin-top:12px;
                ">
                    ✓ Ready for questions
        </div>

        </div>
        """,
            unsafe_allow_html=True
        )

        st.metric(
            "Text chunks",
            st.session_state.chunks_count
        )

    else:

        st.info(
            "Upload a PDF to get started."
        )

    st.markdown("---")

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.markdown("""
    <div style="
        margin-top:40px;
        color:#65718b;
        font-size:12px;
        line-height:1.8;
    ">
        Powered by Python, ChromaDB,
        Sentence Transformers and Groq.
    </div>
    """, unsafe_allow_html=True)


# ---------------- MAIN WEBSITE ----------------

st.markdown("""
<div class="hero">

    <div class="hero-label">
        ✦ YOUR PERSONAL AI KNOWLEDGE SPACE
    </div>

    <h1>
        Chat with your<br>
        <span style="color:#a78bfa">
            documents.
        </span>
    </h1>

    <p>
        Upload your PDFs, explore their content,
        and get intelligent answers in seconds.
        Your knowledge, powered by AI.
    </p>

</div>
""", unsafe_allow_html=True)


# ---------------- FEATURE CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="feature-card">

        <div style="font-size:25px">📄</div>

        <h3>Smart Documents</h3>

        <p>
            Upload your PDF files and let AI
            understand their content.
        </p>

    </div>
    """, unsafe_allow_html=True)


with col2:

    st.markdown("""
    <div class="feature-card">

        <div style="font-size:25px">🔎</div>

        <h3>Semantic Search</h3>

        <p>
            Find meaningful information
            using intelligent retrieval.
        </p>

    </div>
    """, unsafe_allow_html=True)


with col3:

    st.markdown("""
    <div class="feature-card">

        <div style="font-size:25px">✨</div>

        <h3>AI Answers</h3>

        <p>
            Get clear answers based
            on your uploaded documents.
        </p>

    </div>
    """, unsafe_allow_html=True)


# ---------------- CHAT SECTION ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">💬 AI Conversation</div>',
    unsafe_allow_html=True
)

if st.session_state.document_name:

    st.caption(
        f"Chatting with: {st.session_state.document_name}"
    )

else:

    st.caption(
        "Upload and process a PDF to start chatting."
    )


# Display chat history

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat input

question = st.chat_input(
    "Ask anything about your document..."
)

if question:

    if not st.session_state.collection_name:

        st.warning(
            "Please upload and process a PDF first."
        )

    elif not API_KEY:

        st.error(
            "Please configure your GROQ_API_KEY in .env"
        )

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching your document..."
            ):

                try:

                    answer = ask_question(question)

                    st.markdown(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Something went wrong: {e}"
                    )


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">

    ✦ RAG AI Document Assistant

    <br>

    Built with Python · Streamlit · ChromaDB · Groq

</div>
""", unsafe_allow_html=True)
