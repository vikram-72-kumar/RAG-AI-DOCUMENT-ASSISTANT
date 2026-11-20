# RAG AI Document Assistant

An AI-powered document assistant that lets you upload a PDF and ask questions about its contents. The application uses **Retrieval-Augmented Generation (RAG)** to find relevant text from the uploaded document and provide an answer using a Groq-hosted language model.

> **Project status:** Learning / portfolio project. It is designed to demonstrate a basic end-to-end RAG workflow with a Streamlit interface.

## Features

- Upload PDF documents through a web interface.
- Extract text from PDF files.
- Split document text into smaller chunks with overlap.
- Convert text chunks and questions into embeddings using Sentence Transformers.
- Store and search document embeddings with ChromaDB.
- Retrieve relevant text before generating an answer.
- Generate answers using the Groq API.
- Maintain the conversation during the current app session.
- Keep API credentials in a local `.env` file rather than in the source code.

## How it works

1. **Upload:** Select a PDF in the Streamlit sidebar.
2. **Extract:** `pypdf` reads the text from the PDF.
3. **Chunk:** The text is divided into smaller, overlapping sections.
4. **Embed:** `all-MiniLM-L6-v2` converts each section into a vector embedding.
5. **Store:** ChromaDB stores the embeddings and their text chunks.
6. **Retrieve:** A user's question is embedded and used to find similar document chunks.
7. **Generate:** The retrieved context and question are sent to the Groq model, which generates the response.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Main application language |
| Streamlit | Web interface |
| ChromaDB | Vector storage and similarity search |
| Sentence Transformers | Text embedding generation |
| PyPDF | PDF text extraction |
| Groq API | Large language model responses |
| python-dotenv | Loading configuration from `.env` |

## Project structure

```text
rag_ai_document_assistant/
│
├── app.py              # Streamlit application and RAG workflow
├── requirements.txt    # Python dependencies
├── .env                # Local API key and model configuration (do not upload)
├── .env.example        # Example environment-variable names (safe to upload)
├── .gitignore          # Files Git should ignore
├── README.md           # Project documentation
└── chroma_db/          # ChromaDB data, created when the app runs
```

The `chroma_db/` folder is created automatically by the application when it stores document vectors.

## Requirements

- Python 3.10 or newer
- pip
- A Groq account and API key
- An internet connection for the Groq API and the first download of the embedding model

## Installation and setup

### 1. Get the project

Open the project folder in Visual Studio Code. If you are downloading it from GitHub, clone your repository and open the cloned folder.

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd rag_ai_document_assistant
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your repository URL.

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a file named `.env` in the project root (the same folder as `app.py`) and add:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

- Replace `your_groq_api_key_here` with your own API key from the [Groq Console](https://console.groq.com/).
- `GROQ_MODEL` must be an exact model ID available to your Groq account. Check the [Groq model documentation](https://console.groq.com/docs/models) if the configured model returns a model-not-found or access error.
- Do not add quotation marks around the values unless they are part of the value.

You may also create a `.env.example` file containing placeholders, so other developers know which variables to configure:

```env
GROQ_API_KEY=replace_with_your_api_key
GROQ_MODEL=replace_with_a_supported_model_id
```

Never put your real API key in `.env.example` or commit your `.env` file.

### 5. Run the application

From the project root, run:

```bash
streamlit run app.py
```

Streamlit normally opens the application at:

```text
http://localhost:8501
```

## How to use the application

1. Open the local website in your browser.
2. In the sidebar, choose a PDF file.
3. Click **Process Document** and wait for processing to finish.
4. Enter a question about the uploaded document in the chat box.
5. Read the response generated using the retrieved document text.
6. Use **Clear conversation** to clear the visible chat history.

For best results, use PDFs that contain selectable text. Scanned/image-only PDFs may need OCR support, which is not included in the current implementation.

## Configuration

The application reads these environment variables:

| Variable | Description |
| --- | --- |
| `GROQ_API_KEY` | API key used to authenticate with Groq |
| `GROQ_MODEL` | Exact Groq model ID used to generate answers |

The embedding model is configured in `app.py` as `all-MiniLM-L6-v2`. The ChromaDB data directory is configured as `./chroma_db`.

## Troubleshooting

### `404 Model Not Found` or model access error

Check that `GROQ_MODEL` in `.env` exactly matches a model available to your Groq account. Consult the [Groq supported models page](https://console.groq.com/docs/models), save the `.env` file, stop Streamlit with `Ctrl+C`, and start it again.

### `GROQ_API_KEY` is missing

- Confirm that the file is named exactly `.env`, not `.env.txt`.
- Confirm that `.env` is in the same folder as `app.py`.
- Check that `GROQ_API_KEY` is spelled correctly and has a value.
- Restart the Streamlit application after changing `.env`.

### PDF contains no readable text

The current app extracts selectable text with `pypdf`. Image-only or scanned PDFs may produce no text. Use a text-based PDF or add an OCR step to the project.

### The first run takes longer

The Sentence Transformers embedding model may need to download the first time it is used. Later runs can reuse the downloaded model cache.

### Dependency or installation errors

Activate the project's virtual environment and run:

```bash
pip install -r requirements.txt
```

## Security

- Never commit `.env` or publish your Groq API key.
- Add `.env` and local generated data to `.gitignore`.
- If an API key is accidentally pushed to GitHub, revoke or rotate it in the provider console immediately. Removing it from the latest commit alone may not make it safe.

Suggested `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
chroma_db/
.streamlit/secrets.toml
```

## Current limitations

- PDF upload and extraction are supported; Word documents are not handled by the current app code.
- OCR for scanned PDFs is not included.
- The current interface processes one active document at a time. Processing another PDF switches the active document for the current session.
- Chat history is stored in Streamlit session state and is not a permanent conversation archive.
- Answers depend on the quality of the PDF text, retrieval results, and the selected language model. Always verify important information against the source document.
- Authentication, multi-user access controls, rate limiting, automated tests, and production monitoring are not included.

## Future improvements

- Add DOCX and TXT document support.
- Add OCR for scanned PDFs.
- Display page numbers and source snippets with answers.
- Support multiple documents and document collections.
- Add persistent chat history and document management.
- Add automated tests, logging, and deployment configuration.

## Contributing

Suggestions and improvements are welcome. For a change, create a branch, make your update, and open a pull request describing what changed and how it was tested.

## License

No license has been specified yet. Add a `LICENSE` file before presenting this repository as open source. Until then, do not assume others have permission to reuse or distribute the code.

---

Built as a hands-on project to learn **Retrieval-Augmented Generation (RAG)**, embeddings, vector search, LLM integration, and AI application development.
