"""RAG core for chatting with a YouTube video.

Same pipeline as the notebook (transcript -> chunks -> FAISS -> Gemini),
but wrapped in functions so any UI (Streamlit, Gradio, Chainlit) can call it.
Chunks keep their start timestamp so answers can link back to the video.
"""
import re

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Multilingual, so Hindi/Marathi/English transcripts all embed well.
# (all-MiniLM-L6-v2 is English-focused and retrieves poorly on Hindi.)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "gemini-3.6-flash"  # same model name as in your notebook

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant answering questions about a YouTube video.
Answer only from the transcript excerpts below. If they are insufficient,
say you don't know. Reply in the same language as the question.

Transcript excerpts:
{context}

Question: {question}"""
)


def extract_video_id(url_or_id: str) -> str:
    s = url_or_id.strip()
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    raise ValueError("Could not find a YouTube video ID in that input.")


def _build_chunks(snippets, max_chars=1000, overlap_chars=200):
    """Group transcript snippets into ~max_chars chunks, keeping start time."""
    chunks, buf, size, fresh = [], [], 0, 0

    def emit():
        chunks.append(
            Document(
                page_content=" ".join(x.text for x in buf),
                metadata={"start": int(buf[0].start)},
            )
        )

    for s in snippets:
        buf.append(s)
        size += len(s.text) + 1
        fresh += 1
        if size >= max_chars:
            emit()
            tail, tsize = [], 0
            for x in reversed(buf):  # keep the last ~overlap_chars as overlap
                if tsize >= overlap_chars:
                    break
                tail.insert(0, x)
                tsize += len(x.text) + 1
            buf, size, fresh = tail, tsize, 0
    if buf and fresh:
        emit()
    return chunks


def build_index(video_id: str, languages=("hi", "en")):
    """Fetch transcript, chunk it, embed it, and return a FAISS store."""
    snippets = list(YouTubeTranscriptApi().fetch(video_id, languages=list(languages)))
    chunks = _build_chunks(snippets)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.from_documents(chunks, embeddings)


def fmt_time(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def ask(vector_store, question: str, k: int = 4):
    """Return (answer_text, retrieved_docs)."""
    docs = vector_store.similarity_search(question, k=k)
    docs = sorted(docs, key=lambda d: d.metadata["start"])  # chronological order
    context = "\n\n".join(f"[{fmt_time(d.metadata['start'])}] {d.page_content}" for d in docs)
    chain = PROMPT | ChatGoogleGenerativeAI(model=LLM_MODEL) | StrOutputParser()
    return chain.invoke({"context": context, "question": question}), docs
