# Multi-Document Conversational Chatbot

A Streamlit application for asking conversational questions about multiple Word documents. It extracts text from uploaded DOCX files, splits the text into overlapping chunks, indexes those chunks in Chroma, and uses a conversational retrieval chain backed by OpenAI models to answer questions.

## Features

- Upload multiple `.docx` files in one session.
- Split document paragraphs into chunks (800 characters with 150-character overlap).
- Build a Chroma vector store using OpenAI embeddings.
- Ask follow-up questions using a conversational retrieval chain.
- Keep separate chat histories in Streamlit session state.
- Route small talk and conversation-meta questions separately from document questions.
- Display source document names alongside document-grounded answers.
- Summarize long chat histories after the configured message threshold.

## Architecture

```text
DOCX uploads
    |
    v
utils.py: extract paragraph text and split into chunks
    |
    v
rag.py: OpenAI embeddings -> Chroma vector store
    |
    v
ConversationalRetrievalChain <---- chat history
    |
    v
Streamlit chat interface and source display
```

### Main modules

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state, intent routing, chat history and response rendering |
| `utils.py` | DOCX paragraph extraction and recursive text chunking |
| `rag.py` | Document objects, OpenAI embeddings, Chroma indexing and retrieval chain |

## Requirements

- Python 3.10 or later
- An OpenAI API key with access to the models configured by the application
- The packages listed in `requirements.txt`

## Run locally

1. Clone the repository and enter its directory:

   ```bash
   git clone https://github.com/nithish1923/doc-chatbot.git
   cd doc-chatbot
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Configure your API key in the environment. Do not commit secrets:

   Windows PowerShell:

   ```powershell
   $env:OPENAI_API_KEY = "your-api-key"
   ```

   macOS / Linux:

   ```bash
   export OPENAI_API_KEY="your-api-key"
   ```

5. Start the application:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL printed by Streamlit, upload one or more DOCX files, and select **OK** to build the document index.

## How retrieval works

1. The uploader accepts DOCX files.
2. `utils.py` reads paragraph text from each file and splits it into chunks.
3. `rag.py` creates document embeddings and stores them in a Chroma vector store.
4. A retriever selects up to four relevant chunks for each question.
5. The conversational retrieval chain generates an answer using the retrieved context and chat history.

The document-answer prompt instructs the model to use the supplied documents and say when information is missing. This is a prompt-level constraint, not a guarantee that every generated answer is factually correct; verify important answers against the original files.

## Current implementation notes and limitations

- Only DOCX paragraph text is extracted. Tables, headers, footers, images and scanned content are not currently parsed.
- The vector store is created in a temporary directory for the current processing run; persistent indexing across application restarts is not configured.
- Chat sessions are held in Streamlit session state and are not backed by a database.
- The intent classifier and chat models are configured in `app.py`; model selection is not currently exposed as a user setting.
- The application requires an OpenAI API key for embeddings and model calls. API usage may incur charges.
- Uploaded documents may contain sensitive information. Use only documents you are authorized to process and review your organization's data-handling requirements before using this application with confidential material.

## Configuration and security

Set `OPENAI_API_KEY` as an environment variable before launching the app. Never hard-code API keys or commit them to the repository. If a key is exposed, revoke it and create a replacement.

## License

No license file is currently included. Add a license before redistributing or reusing this project.
