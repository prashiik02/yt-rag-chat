# Chat with a YouTube Video 🎬

A RAG (Retrieval-Augmented Generation) app that lets you ask questions about any YouTube video and get answers grounded in its transcript — with clickable timestamps linking back to the source moment.

Built with LangChain, FAISS, and Google Gemini, wrapped in a Streamlit chat UI.

## Features
- Paste any YouTube URL or video ID
- Supports multiple transcript languages (Hindi, English, and others)
- Chat interface with conversation history
- Source excerpts shown with timestamps linking directly to the video
- Adjustable number of retrieved excerpts

## How it works
1. Fetches the video's transcript via `youtube-transcript-api`
2. Splits it into overlapping chunks, keeping each chunk's start time
3. Embeds chunks with a multilingual sentence-transformers model and indexes them in FAISS
4. On each question, retrieves the most relevant chunks and passes them to Gemini to generate a grounded answer

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Add your Google API key in `.streamlit/secrets.toml`:
```toml
GOOGLE_API_KEY = "your-key-here"
```
(or set it as an environment variable instead)

## Run

```bash
streamlit run app.py
```

Then open `http://localhost:8501`, paste a YouTube link in the sidebar, and click **Load video**.

## Project structure
```
├── app.py           # Streamlit UI
├── rag_core.py       # RAG pipeline (transcript fetch, chunking, retrieval, generation)
└── requirements.txt
```

## Notes
- The first video you load downloads the embedding model (a few hundred MB), so it's slower once and fast after.
- Videos with captions disabled or no transcript in the selected languages will show an error in the sidebar.

## Possible improvements
- Conversation memory for follow-up questions
- Streaming responses
- Whole-video summarization for long videos
- Persisting the FAISS index across sessions
