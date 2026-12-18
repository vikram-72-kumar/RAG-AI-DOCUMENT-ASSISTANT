import os
import uuid
import html

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------- CONFIGURATION ----------------

load_dotenv()

st.set_page_config(
    page_title="RAG AI | Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_setting(name, default=None):
    """Read a setting from Streamlit Cloud secrets or the local .env file."""
    try:
        value = st.secrets.get(name)
        if value is not None:
            return value
    except Exception:
        # st.secrets may not exist when running locally without secrets.toml.
        pass
    return os.getenv(name, default)


API_KEY = get_setting("GROQ_API_KEY")
MODEL_NAME = get_setting("GROQ_MODEL", "openai/gpt-oss-120b")

# ---------------- CUSTOM CSS ----------------

st.html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 80% 0%, rgba(104, 70, 220, 0.15), transparent 35%),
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
        line-height: 1.15;
    }

    .hero p {
        color: #9ca8c0;
        font-size: 15px;
        line-height: 1.7;
        max-width: 720px;
    }

    .feature-card {
        background: linear-gradient(135deg, rgba(124, 88, 245, 0.15), rgba(35, 45, 75, 0.30));
        border: 1px solid rgba(167, 139, 250, 0.22);
        border-radius: 18px;
        padding: 22px;
        min-height: 170px;
        margin-bottom: 15px;
    }

    .feature-icon {
        font-size: 25px;
        margin-bottom: 12px;
    }

    .feature-card h3 {
        color: #ffffff;
        font-size: 17px;
        margin: 0 0 8px 0;
    }

    .feature-card p {
        color: #9ca8c0;
        font-size: 13px;
        line-height: 1.7;
        margin: 0;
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
        letter-spacing: 0.6px;
    }

    .stat-value {
        color: #ffffff;
        font-size: 14px;
        font-weight: 600;
        margin-top: 8px;
        overflow-wrap: anywhere;
    }

    .stat-ready {
        color: #a78bfa;
        font-size: 12px;
        margin-top: 12px;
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
        background: linear-gradient(135deg, #7c5cf5, #5b42cf);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 18px;
        font-weight: 600;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #9578ff, #7358e8);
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
        line-height: 1.8;
    }
    </style>
    """
)

# ---------------- LOAD MODELS AND DATABASE ----------------


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_database():
    return chromadb.PersistentClient(path="./chroma_db")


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
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def split_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def process_pdf(pdf):
    text = extract_pdf_text(pdf)

    if not text.strip():
        raise ValueError(
            "No readable text was found. This may be a scanned PDF; OCR would be needed for it."
        )

    chunks = split_text(text)
    if not chunks:
        raise ValueError("No text chunks could be created from this PDF.")

    collection_name = "document_" + uuid.uuid4().hex[:12]
    collection = db.create_collection(collection_name)

    embeddings = embedder.encode(
        chunks,
        show_progress_bar=False,
    ).tolist()

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
    )

    return collection_name, len(chunks)

# ---------------- RAG QUESTION ANSWERING ----------------


def ask_question(question):
    if not st.session_state.collection_name:
        return "Please upload and process a PDF first."

    collection = db.get_collection(st.session_state.collection_name)
    total_chunks = collection.count()
    if total_chunks == 0:
        return "No searchable text was found in this document."

    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(4, total_chunks),
    )

    documents = results.get("documents", [[]])[0]
    context = "\n\n".join(documents)

    if not context.strip():
        return "I could not find relevant information in this document."

    client = Groq(api_key=API_KEY)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI document assistant. Answer using only the provided "
                    "document context. Explain answers in simple, clear language. If the answer "
                    "is not present in the context, say that the information was not found in "
                    "the uploaded document. Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": f"DOCUMENT CONTEXT:\n\n{context}\n\nUSER QUESTION:\n\n{question}",
            },
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content or "The AI returned an empty response."

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.html(
        """
        <div style="padding: 5px 0 20px 0;">
            <div style="font-size: 28px; font-weight: 800; color: white;">
                ✦ RAG<span style="color:#a78bfa">AI</span>
            </div>
            <div style="color:#8995ad; font-size:12px; margin-top:5px;">
                INTELLIGENT DOCUMENT ASSISTANT
            </div>
        </div>
        """
    )

    st.divider()
    st.html('<div class="section-title">📂 Your document</div>')

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        st.caption(f"Selected: {uploaded_file.name}")

        if st.button("✨ Process Document", use_container_width=True):
            with st.spinner("Reading and processing document..."):
                try:
                    collection_name, count = process_pdf(uploaded_file)
                    st.session_state.collection_name = collection_name
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.chunks_count = count
                    st.session_state.messages = []
                    st.success("Document processed successfully!")
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")

    st.divider()
    st.html('<div class="section-title">📊 Document status</div>')

    if st.session_state.document_name:
        safe_document_name = html.escape(st.session_state.document_name)
        st.html(
            f"""
            <div class="stat-card">
                <div class="stat-label">CURRENT DOCUMENT</div>
                <div class="stat-value">📄 {safe_document_name}</div>
                <div class="stat-ready">✓ Ready for questions</div>
            </div>
            """
        )
        st.metric("Text chunks", st.session_state.chunks_count)
    else:
        st.info("Upload a PDF to get started.")

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.html(
        """
        <div style="margin-top:40px; color:#65718b; font-size:12px; line-height:1.8;">
            Powered by Python, ChromaDB,<br>
            Sentence Transformers and Groq.
        </div>
        """
    )

# ---------------- MAIN WEBSITE ----------------

st.html(
    """
    <div class="hero">
        <div class="hero-label">✦ YOUR PERSONAL AI KNOWLEDGE SPACE</div>
        <h1>Chat with your<br><span style="color:#a78bfa">documents.</span></h1>
        <p>
            Upload your PDFs, explore their content, and get intelligent answers in seconds.
            Your knowledge, powered by AI.
        </p>
    </div>
    """
)

# ---------------- FEATURE CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.html(
        """
        <div class="feature-card">
            <div class="feature-icon">📄</div>
            <h3>Smart Documents</h3>
            <p>Upload your PDF files and let AI understand their content.</p>
        </div>
        """
    )

with col2:
    st.html(
        """
        <div class="feature-card">
            <div class="feature-icon">🔎</div>
            <h3>Semantic Search</h3>
            <p>Find meaningful information using intelligent retrieval.</p>
        </div>
        """
    )

with col3:
    st.html(
        """
        <div class="feature-card">
            <div class="feature-icon">✨</div>
            <h3>AI Answers</h3>
            <p>Get clear answers based on your uploaded documents.</p>
        </div>
        """
    )

# ---------------- CHAT SECTION ----------------

st.divider()
st.html('<div class="section-title">💬 AI Conversation</div>')

if st.session_state.document_name:
    st.caption(f"Chatting with: {st.session_state.document_name}")
else:
    st.caption("Upload and process a PDF to start chatting.")

# Display previous conversation. Keep st.markdown here because messages are Markdown, not raw HTML.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask anything about your document...")

if question:
    if not st.session_state.collection_name:
        st.warning("Please upload and process a PDF first.")
    elif not API_KEY:
        st.error("Please configure GROQ_API_KEY in your .env file or Streamlit secrets.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your document..."):
                try:
                    answer = ask_question(question)
                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")

# ---------------- FOOTER ----------------

st.html(
    """
    <div class="footer">
        ✦ RAG AI Document Assistant<br>
        Built with Python · Streamlit · ChromaDB · Groq
    </div>
    """
)
