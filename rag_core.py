"""RAG core for chatting with one or more YouTube videos.

Pipeline: transcript -> timestamped chunks -> FAISS (saved to disk) -> Gemini.

- Follow-up questions are rewritten into standalone ones using the chat history,
  so "explain that more" retrieves the right part of the video.
- Questions about the whole video (summaries, outlines, key points) skip retrieval
  and read the full transcript, with map-reduce notes for very long videos.
- Indexes are saved under ./indexes, so a video is only embedded once.
- Several videos can be searched together; answers cite [m:ss] / [V2 m:ss] tags
  that linkify() turns into clickable YouTube links.
- Answers stream token by token.

UI-agnostic: Streamlit, Gradio or Chainlit can all call these functions.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Literal

import requests
from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Multilingual, so Hindi/Marathi/English transcripts all embed well.
# (all-MiniLM-L6-v2 is English-focused and retrieves poorly on Hindi.)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "gemini-3.6-flash"

INDEX_DIR = Path(__file__).parent / "indexes"
INDEX_VERSION = 2  # bump when chunking/embedding changes so old indexes get rebuilt

HISTORY_MESSAGES = 6          # how many past chat messages the LLM sees
FULL_CONTEXT_CHARS = 400_000  # whole-video questions: send the full transcript up to this size
MAP_PART_CHARS = 60_000       # ...beyond that, take notes part by part (map-reduce)


# ---------------------------------------------------------------------------
# Cached clients: created once per process, reused for every question
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # Normalized vectors make distances comparable across different videos' indexes.
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=LLM_MODEL)


def _text(message) -> str:
    """Message text across langchain-core versions (.text was a method before 1.0)."""
    t = message.text
    return t() if callable(t) else (t or "")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def extract_video_id(url_or_id: str) -> str:
    s = url_or_id.strip()
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    raise ValueError("Could not find a YouTube video ID in that input.")


def fmt_time(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_time(stamp: str) -> int:
    total = 0
    for part in stamp.split(":"):
        total = total * 60 + int(part)
    return total


def fetch_title(video_id: str) -> str:
    """Video title via YouTube's public oEmbed endpoint (no API key needed)."""
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=5,
        )
        r.raise_for_status()
        return r.json().get("title") or video_id
    except Exception:
        return video_id


def _build_chunks(snippets, video_id: str, max_chars=1000, overlap_chars=200):
    """Group transcript snippets into ~max_chars chunks, keeping start time."""
    chunks, buf, size, fresh = [], [], 0, 0

    def emit():
        chunks.append(
            Document(
                page_content=" ".join(x.text for x in buf),
                metadata={"start": int(buf[0].start), "video_id": video_id},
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


# ---------------------------------------------------------------------------
# Indexing + persistence
# ---------------------------------------------------------------------------

@dataclass
class VideoIndex:
    video_id: str
    title: str
    languages: tuple[str, ...]
    language_code: str              # transcript language actually used
    store: FAISS
    segments: list[dict] = field(repr=False)  # full transcript, non-overlapping [{start, text}]

    @property
    def key(self) -> str:
        return video_key(self.video_id, self.languages)


def video_key(video_id: str, languages) -> str:
    return f"{video_id}|{'-'.join(languages)}"


def _index_path(video_id: str, languages) -> Path:
    return INDEX_DIR / f"{video_id}__{'-'.join(languages)}"


def _read_meta(path: Path) -> dict | None:
    meta_file = path / "meta.json"
    if not (meta_file.exists() and (path / "index.faiss").exists()):
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("index_version") != INDEX_VERSION or meta.get("embedding_model") != EMBEDDING_MODEL:
        return None  # built with old settings: rebuild
    return meta


def load_or_build(video_id: str, languages=("hi", "en")) -> VideoIndex:
    """Load the saved index for this video, or fetch + embed + save it."""
    languages = tuple(languages)
    path = _index_path(video_id, languages)

    meta = _read_meta(path)
    if meta is not None:
        # allow_dangerous_deserialization: these pickles are files this app wrote itself.
        store = FAISS.load_local(str(path), get_embeddings(), allow_dangerous_deserialization=True)
        return VideoIndex(video_id, meta["title"], languages, meta["language_code"], store, meta["segments"])

    transcript = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    snippets = list(transcript)
    language_code = getattr(transcript, "language_code", languages[0])

    chunks = _build_chunks(snippets, video_id)
    store = FAISS.from_documents(chunks, get_embeddings())
    segments = [
        {"start": d.metadata["start"], "text": d.page_content}
        for d in _build_chunks(snippets, video_id, max_chars=1500, overlap_chars=0)
    ]
    title = fetch_title(video_id)

    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    (path / "meta.json").write_text(
        json.dumps(
            {
                "index_version": INDEX_VERSION,
                "embedding_model": EMBEDDING_MODEL,
                "video_id": video_id,
                "title": title,
                "languages": list(languages),
                "language_code": language_code,
                "saved_at": time.time(),
                "segments": segments,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return VideoIndex(video_id, title, languages, language_code, store, segments)


def list_saved_videos() -> list[dict]:
    """Saved videos, newest first: [{key, video_id, title, languages, language_code}]."""
    if not INDEX_DIR.exists():
        return []
    out = []
    for path in INDEX_DIR.iterdir():
        meta = _read_meta(path) if path.is_dir() else None
        if meta:
            langs = tuple(meta["languages"])
            out.append(
                {
                    "key": video_key(meta["video_id"], langs),
                    "video_id": meta["video_id"],
                    "title": meta["title"],
                    "languages": langs,
                    "language_code": meta["language_code"],
                    "saved_at": meta.get("saved_at", 0),
                }
            )
    return sorted(out, key=lambda m: m["saved_at"], reverse=True)


def delete_saved_video(video_id: str, languages) -> None:
    shutil.rmtree(_index_path(video_id, languages), ignore_errors=True)


# ---------------------------------------------------------------------------
# Query planning: conversation memory + routing
# ---------------------------------------------------------------------------

class QueryPlan(BaseModel):
    standalone_question: str = Field(
        description="The user's latest message rewritten as a self-contained question, "
        "using the chat history to resolve references. Same language as the user."
    )
    scope: Literal["specific", "whole_video"] = Field(
        description="'whole_video' if a good answer needs the entire video (summary, key points, "
        "outline, main topics, overall message, comparing whole videos); otherwise 'specific'."
    )


PLAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You prepare questions for a search over YouTube video transcripts.\n"
            "1. Rewrite the user's latest message as a standalone question that makes sense "
            "without the chat history (resolve words like 'it', 'that', 'he', 'more'). "
            "Keep the user's language.\n"
            "2. Pick the scope: 'whole_video' for summaries, key points, outlines, main topics, "
            "the overall message, or comparing whole videos; 'specific' for everything else.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


@lru_cache(maxsize=1)
def _get_planner():
    return get_llm().with_structured_output(QueryPlan)


def plan_query(question: str, history_msgs) -> QueryPlan:
    try:
        plan = _get_planner().invoke(PLAN_PROMPT.format_messages(history=history_msgs, question=question))
        if isinstance(plan, QueryPlan) and plan.standalone_question.strip():
            return plan
    except Exception:
        pass  # planning is an optimisation; fall back to plain retrieval
    return QueryPlan(standalone_question=question, scope="specific")


def _to_messages(history) -> list:
    msgs = []
    for m in list(history)[-HISTORY_MESSAGES:]:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        msgs.append(cls(content=m["content"]))
    return msgs


# ---------------------------------------------------------------------------
# Retrieval + context building
# ---------------------------------------------------------------------------

def _labels(videos) -> dict[str, VideoIndex]:
    return {f"V{i}": v for i, v in enumerate(videos, 1)}


def _tag(label: str, start: int, multi: bool) -> str:
    return f"[{label} {fmt_time(start)}]" if multi else f"[{fmt_time(start)}]"


def retrieve(videos, query: str, k: int = 4) -> list[Document]:
    """Top-k chunks across all selected videos, in video then time order."""
    hits = []
    for v in videos:
        hits.extend(v.store.similarity_search_with_score(query, k=k))
    hits.sort(key=lambda h: h[1])  # L2 distance on normalized vectors: smaller = closer
    docs = [d for d, _ in hits[:k]]
    order = {v.video_id: i for i, v in enumerate(videos)}
    return sorted(docs, key=lambda d: (order.get(d.metadata.get("video_id"), 0), d.metadata["start"]))


def _specific_context(videos, docs) -> str:
    multi = len(videos) > 1
    label_of = {v.video_id: lab for lab, v in _labels(videos).items()}
    return "\n\n".join(
        f"{_tag(label_of.get(d.metadata.get('video_id'), 'V1'), d.metadata['start'], multi)} {d.page_content}"
        for d in docs
    )


def _split(text: str, size: int) -> list[str]:
    parts, cur, n = [], [], 0
    for line in text.split("\n"):
        if cur and n + len(line) > size:
            parts.append("\n".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += len(line) + 1
    if cur:
        parts.append("\n".join(cur))
    return parts


MAP_PROMPT = ChatPromptTemplate.from_template(
    "Below is one consecutive part of the transcript of the YouTube video \"{title}\".\n"
    "Write concise notes on everything in it that helps answer: {question}\n"
    "Put the timestamp tag (exactly as written, e.g. [12:34]) next to each note. "
    "Write in the language of the question.\n\n{excerpt}"
)


def _whole_context(videos, question: str) -> str:
    """Full transcript(s); map-reduce into notes if too long for one prompt."""
    multi = len(videos) > 1
    texts = [
        (lab, v, "\n".join(f"{_tag(lab, s['start'], multi)} {s['text']}" for s in v.segments))
        for lab, v in _labels(videos).items()
    ]
    full = "\n\n".join(f"## {lab}: {v.title}\n{t}" for lab, v, t in texts)
    if len(full) <= FULL_CONTEXT_CHARS:
        return full

    batch = [
        MAP_PROMPT.format_messages(title=f"{lab}: {v.title}", question=question, excerpt=piece)
        for lab, v, t in texts
        for piece in _split(t, MAP_PART_CHARS)
    ]
    notes = get_llm().batch(batch, config={"max_concurrency": 4})
    return "Notes from consecutive parts of the transcript(s):\n\n" + "\n\n".join(_text(n) for n in notes)


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant answering questions about YouTube videos.\n"
            "Answer only from the transcript material below. If it is insufficient, say you don't know.\n"
            "Reply in the same language as the user's latest question.\n"
            "When a point comes from a specific moment, cite its timestamp tag exactly as it "
            "appears in the material, e.g. {cite_example}.\n\n"
            "Videos:\n{video_list}\n\n"
            "Transcript material:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


@dataclass
class Answer:
    stream: Iterator[str]   # answer text, streamed
    docs: list[Document]    # retrieved chunks (empty for whole-video answers)
    scope: str              # "specific" or "whole_video"
    search_query: str       # standalone question used for retrieval


def ask(videos: list[VideoIndex], question: str, history=(), k: int = 4) -> Answer:
    """Plan, retrieve, and return a streaming answer.

    history: earlier messages as [{"role": "user"|"assistant", "content": str}].
    """
    history_msgs = _to_messages(history)
    plan = plan_query(question, history_msgs)
    multi = len(videos) > 1

    if plan.scope == "whole_video":
        docs = []
        context = _whole_context(videos, plan.standalone_question)
    else:
        docs = retrieve(videos, plan.standalone_question, k)
        context = _specific_context(videos, docs)

    messages = ANSWER_PROMPT.format_messages(
        cite_example="[V1 3:15]" if multi else "[3:15]",
        video_list="\n".join(f"{lab}: {v.title}" for lab, v in _labels(videos).items()),
        context=context,
        history=history_msgs,
        question=question,
    )

    def stream() -> Iterator[str]:
        for chunk in get_llm().stream(messages):
            t = _text(chunk)
            if t:
                yield t

    return Answer(stream(), docs, plan.scope, plan.standalone_question)


_TS = re.compile(r"\[(?:(V\d+)\s+)?(\d{1,2}:\d{2}(?::\d{2})?)\](?!\()")


def linkify(text: str, videos: list[VideoIndex]) -> str:
    """Turn [m:ss] / [V2 m:ss] citations into markdown links to that moment."""
    labels = _labels(videos)

    def repl(m: re.Match) -> str:
        label, stamp = m.group(1), m.group(2)
        video = labels.get(label) if label else (videos[0] if len(videos) == 1 else None)
        if video is None:
            return m.group(0)
        return f"[{m.group(0)[1:-1]}](https://youtu.be/{video.video_id}?t={parse_time(stamp)})"

    return _TS.sub(repl, text)
