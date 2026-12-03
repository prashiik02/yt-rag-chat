# 🎬 Chat with YouTube Videos

Ask questions about one or more YouTube videos and get answers grounded in their transcripts, with clickable timestamps that jump to the exact moment in the video.

A Retrieval-Augmented Generation (RAG) app built with **LangChain**, **FAISS**, **Google Gemini** and a **Streamlit** chat UI.

---

## Features

- **Any YouTube link**: watch, `youtu.be`, shorts, embed and live URLs, or a bare 11-character video ID.
- **Multilingual transcripts**: choose from Hindi, English, Marathi, Tamil, Telugu and Bengali, in priority order. Retrieval uses a multilingual embedding model, so non-English videos work well.
- **Conversation memory**: follow-ups like *"explain that in more detail"* are rewritten into standalone questions using the chat history.
- **Smart routing**: specific questions retrieve the most relevant excerpts. Whole-video questions (summaries, key points, outlines) read the full transcript instead.
- **Long-video support**: transcripts too large for one prompt are handled with map-reduce, taking notes part by part and then answering from the notes.
- **Multi-video chat**: select several videos and ask across all of them. Answers say which video each point came from (`V1`, `V2`, …).
- **Clickable citations**: `[3:15]` tags in answers and in the **Sources** panel link straight to that moment on YouTube.
- **Streaming answers**: responses appear token by token.
- **Persistent indexes**: each video is embedded once and saved to disk, so it reopens instantly, even after a restart.
- **Docker-ready**: ships with a Dockerfile and Compose file.

---

## How it works

```
YouTube URL ──► transcript ──► timestamped chunks ──► embeddings ──► FAISS index (saved to disk)
                                                                            │
 question + chat history ──► Gemini "planner" ──► standalone question + scope
                                                         │
                          ┌──────────────────────────────┴───────────────────────────┐
                    scope = specific                                         scope = whole_video
                 top-k chunks across selected videos                  full transcript (or map-reduce notes)
                          └──────────────────────────────┬───────────────────────────┘
                                                         ▼
                                   Gemini streams a grounded answer with [m:ss] citations
                                                         ▼
                                    UI turns citations into links to that moment
```

**Indexing** (once per video and language set)
1. Fetch the transcript with [`youtube-transcript-api`](https://github.com/jdepoix/youtube-transcript-api) and the title via YouTube's public oEmbed endpoint (no API key needed).
2. Group transcript snippets into ~1000-character chunks with ~200 characters of overlap, keeping each chunk's start time and video ID.
3. Embed the chunks with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (normalized vectors) and store them in FAISS.
4. Save the index plus a `meta.json` (title, language, full non-overlapping transcript segments) under `indexes/`.

**Answering** (every question)
1. **Plan**: one quick Gemini call rewrites the latest message into a standalone question using the last 6 chat messages and classifies its scope as `specific` or `whole_video`. If planning fails, the app falls back to plain retrieval.
2. **Gather context**:
   - `specific`: retrieve the top-*k* chunks across all selected videos (default 4, adjustable from 2 to 8 in the sidebar).
   - `whole_video`: send the full transcript. Above 400,000 characters it is split into ~60,000-character parts, Gemini takes notes on each in parallel, and the answer is written from those notes.
3. **Answer**: Gemini streams a reply using only the provided material, in the language of your question, and says so if the material is insufficient.
4. **Link**: `[m:ss]` and `[V2 m:ss]` citations become `https://youtu.be/<id>?t=<seconds>` links.

---

## Getting started

### Prerequisites
- Python 3.12 (the version used by the Docker image)
- A [Google AI Studio](https://aistudio.google.com/) API key for Gemini

### Install

```bash
git clone https://github.com/prashiik02/yt-rag-chat.git
cd yt-rag-chat

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For an exact, reproducible install of the tested versions, use `pip install -r requirements.lock.txt` instead.

### Configure your API key

Either create `.streamlit/secrets.toml`:

```toml
GOOGLE_API_KEY = "your-key-here"
```

or set an environment variable:

```bash
export GOOGLE_API_KEY="your-key-here"     # Windows PowerShell: $env:GOOGLE_API_KEY="your-key-here"
```

Both `.streamlit/secrets.toml` and `.env` are git-ignored.

### Run

```bash
streamlit run app.py
```

Open <http://localhost:8501>, paste a YouTube link in the sidebar and click **Load video**. Loaded videos appear under **Your videos**; select several to chat across them.

> The first load downloads the embedding model (a few hundred MB), so it is slower once and fast afterwards.

---

## Run with Docker

The image uses CPU-only PyTorch and bakes the embedding model in at build time, so startup never waits on a download.

1. Put your key in an env file. The Compose file expects it at `/etc/yt-rag.env`:
   ```
   GOOGLE_API_KEY=your-key-here
   ```
   To keep the file elsewhere, change the `env_file` path in `docker-compose.yml`.
2. Build and start:
   ```bash
   docker compose up -d --build
   ```
3. Open <http://localhost:8501>.

Saved indexes live in `./indexes`, mounted into the container, so they survive rebuilds and restarts. The container runs as UID 1000, so make sure that folder is writable by that user. The image includes a health check against Streamlit's `/_stcore/health` endpoint and restarts automatically (`unless-stopped`).

---

## Using the app

| Where | What it does |
|---|---|
| **Add a video** | Paste a URL or ID, pick transcript languages in priority order, click **Load video**. |
| **Your videos** | Pick one or more saved videos to chat with. **Manage saved videos** deletes a saved index. |
| **Settings** | Set how many excerpts are retrieved per question (2–8) and clear the chat. |
| **Chat panel** | Ask anything. Suggested-question buttons are provided. Answers stream in and carry timestamp links. |
| **Sources** | Expand it under an answer to see the retrieved excerpts, the standalone query used, and links to each moment. Whole-video answers show *"Answered from the full transcript"* instead. |

Example questions: *"Summarize the key points"*, *"What examples are given?"*, *"Compare what these videos say"*, *"What do they agree on?"*

---

## Project structure

```
├── app.py                         # Streamlit UI: sidebar, video selection, chat, sources
├── rag_core.py                    # RAG pipeline: transcripts, chunking, indexes, planning, retrieval, answering
├── requirements.txt               # direct dependencies, as version ranges
├── requirements.lock.txt          # every package pinned to the tested version
├── Dockerfile                     # CPU-only PyTorch image with the embedding model baked in
├── docker-compose.yml             # one-command deployment, mounts ./indexes
├── rag_yt_chat_langchain.ipynb    # original step-by-step prototype notebook (Colab)
└── indexes/                       # saved FAISS indexes, one folder per video (git-ignored, created on first load)
```

`rag_core.py` has no UI code, so Gradio, Chainlit or a CLI can call `load_or_build()`, `ask()` and `linkify()` directly.

### Key settings in `rag_core.py`

| Constant | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual embeddings for Hindi, Marathi, English and more |
| `LLM_MODEL` | `gemini-3.6-flash` | Gemini model used for planning, notes and answers |
| `INDEX_VERSION` | `2` | Bump it after changing chunking or the embedding model, and old indexes are rebuilt automatically |
| `HISTORY_MESSAGES` | `6` | Past chat messages the model sees |
| `FULL_CONTEXT_CHARS` | `400,000` | Largest transcript sent whole for whole-video questions |
| `MAP_PART_CHARS` | `60,000` | Part size for map-reduce on very long videos |

---

## Tech stack

- **UI**: Streamlit
- **Orchestration**: LangChain (`langchain-core`, `langchain-community`)
- **LLM**: Google Gemini via `langchain-google-genai`
- **Embeddings**: sentence-transformers via `langchain-huggingface`
- **Vector store**: FAISS (`faiss-cpu`)
- **Transcripts**: `youtube-transcript-api`

---

## Limitations and troubleshooting

- **"This video has captions disabled"** or **"No transcript found"**: the video has no transcript in the languages you selected. Add more languages in the sidebar, or try another video.
- **Answers only come from the transcript**: if the video doesn't cover a topic, the assistant says it doesn't know. Quality depends on the transcript, and auto-generated captions can contain errors.
- **Indexes are tied to the transcript languages you pick**: loading the same video with a different language list creates a separate index.
- **Never commit `indexes/`**: FAISS indexes are loaded with pickle deserialization, which is safe only for files this app wrote itself. Don't load indexes from untrusted sources.

---

## Roadmap ideas

- Support for playlists and whole channels
- Choice of Gemini model from the UI
- Export chat history with citations

---

## Acknowledgements

Built on [LangChain](https://www.langchain.com/), [FAISS](https://github.com/facebookresearch/faiss), [Sentence-Transformers](https://www.sbert.net/), [Streamlit](https://streamlit.io/), [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) and [Google Gemini](https://ai.google.dev/).
