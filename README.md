# Chat with YouTube Videos 🎬

A RAG (Retrieval-Augmented Generation) app that lets you ask questions about one or more YouTube videos and get answers grounded in their transcripts — with clickable timestamps linking back to the source moment.

Built with LangChain, FAISS, and Google Gemini, wrapped in a Streamlit chat UI.

## Features
- Paste any YouTube URL or video ID (watch, youtu.be, shorts, embed, live links)
- Supports multiple transcript languages (Hindi, English, Marathi and others)
- **Conversation memory** — follow-ups like "explain that in more detail" are understood in context
- **Streaming answers**, token by token
- **Whole-video questions** (summaries, key points, outlines) read the full transcript instead of a few excerpts; very long videos are handled with map-reduce
- **Chat across multiple videos** at once, with answers citing which video each point came from
- **Saved indexes** — each video is embedded once and reopens instantly, even after a restart
- Timestamps in answers and in the Sources panel link straight to that moment in the video

## How it works
1. Fetches the video's transcript via `youtube-transcript-api` and its title via YouTube oEmbed
2. Splits it into overlapping chunks, keeping each chunk's start time and video ID
3. Embeds chunks with a multilingual sentence-transformers model, indexes them in FAISS, and saves the index to `indexes/`
4. For each question, Gemini first rewrites it into a standalone question using the chat history and decides its scope:
   - **specific** → retrieve the top-k chunks across all selected videos
   - **whole video** → use the full transcript (or notes from each part, for very long videos)
5. Gemini streams an answer grounded in that material, citing `[m:ss]` timestamps that the UI turns into links

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For an exact, reproducible install (the tested versions), use `pip install -r requirements.lock.txt` instead.

Add your Google API key in `.streamlit/secrets.toml`:
```toml
GOOGLE_API_KEY = "your-key-here"
```
(or set it as an environment variable instead)

## Run

```bash
streamlit run app.py
```

Then open `http://localhost:8501`, paste a YouTube link in the sidebar, and click **Load video**. Loaded videos appear under **Your videos**; select several to chat across them.

## Project structure
```
├── app.py            # Streamlit UI
├── rag_core.py       # RAG pipeline (transcripts, chunking, indexes, planning, retrieval, streaming answers)
├── indexes/          # saved FAISS indexes, one folder per video (git-ignored, created on first load)
├── requirements.txt       # direct dependencies, as version ranges
└── requirements.lock.txt  # every package pinned to the tested version
```

## Notes
- The first video you load downloads the embedding model (a few hundred MB), so it's slower once and fast after.
- Each question makes one quick Gemini call to plan the search, then streams the answer.
- Changing the chunking or embedding model? Bump `INDEX_VERSION` in `rag_core.py` and old indexes are rebuilt automatically.
- Videos with captions disabled or no transcript in the selected languages will show an error in the sidebar.
