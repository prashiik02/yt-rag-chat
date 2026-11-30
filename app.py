import os

import streamlit as st
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled

from rag_core import (
    ask,
    delete_saved_video,
    extract_video_id,
    fmt_time,
    linkify,
    list_saved_videos,
    load_or_build,
)

st.set_page_config(page_title="Chat with YouTube videos", page_icon="🎬", layout="wide")

# API key: Streamlit secrets, or the GOOGLE_API_KEY environment variable
try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass  # no secrets.toml: rely on the environment variable


@st.cache_resource(show_spinner=False)
def get_video(video_id: str, languages: tuple):
    # Loads from ./indexes if saved, otherwise fetches + embeds + saves.
    return load_or_build(video_id, languages)


ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("selected", [])

# ---------- Sidebar ----------
with st.sidebar:
    st.header("🎬 Add a video")
    url = st.text_input("YouTube URL or ID", placeholder="https://youtu.be/pAl5tBLFPw8")
    langs = st.multiselect(
        "Transcript languages (in priority order)",
        ["hi", "en", "mr", "ta", "te", "bn"],
        default=["hi", "en"],
    )
    if st.button("Load video", type="primary", use_container_width=True):
        if not url:
            st.error("Paste a YouTube link first.")
        elif not langs:
            st.error("Pick at least one transcript language.")
        else:
            try:
                vid = extract_video_id(url)
                with st.spinner("Fetching transcript and building index…"):
                    video = get_video(vid, tuple(langs))
                if video.key not in ss.selected:
                    ss.selected = ss.selected + [video.key]
            except ValueError as e:
                st.error(str(e))
            except TranscriptsDisabled:
                st.error("This video has captions disabled.")
            except NoTranscriptFound:
                st.error("No transcript found in the selected languages. Try adding more.")
            except Exception as e:
                st.error(f"Could not load video: {e}")

    saved = list_saved_videos()
    by_key = {s["key"]: s for s in saved}
    ss.selected = [k for k in ss.selected if k in by_key]  # drop deleted videos

    st.header("📚 Your videos")
    if not saved:
        st.caption("Videos you load are saved here, so they open instantly next time.")
    else:
        st.multiselect(
            "Chat with",
            options=list(by_key),
            key="selected",
            format_func=lambda k: f"{by_key[k]['title']} ({by_key[k]['language_code']})",
            placeholder="Pick one or more videos",
        )
        with st.expander("Manage saved videos"):
            for s in saved:
                c1, c2 = st.columns([5, 1])
                c1.caption(s["title"])
                if c2.button("🗑", key=f"del_{s['key']}", help="Delete this saved index"):
                    delete_saved_video(s["video_id"], s["languages"])
                    get_video.clear()
                    st.rerun()

    st.header("⚙️ Settings")
    k = st.slider("Excerpts retrieved per question", 2, 8, 4)
    if st.button("Clear chat", use_container_width=True):
        ss.messages = []

# ---------- Main area ----------
st.title("Chat with YouTube videos")

if not ss.selected:
    st.info("Paste a YouTube link in the sidebar and click **Load video**, or pick a saved video.")
    st.stop()

try:
    with st.spinner("Opening saved videos…"):
        videos = [get_video(by_key[k]["video_id"], tuple(by_key[k]["languages"])) for k in ss.selected]
except Exception as e:
    st.error(f"Could not open a saved video: {e}")
    st.stop()

multi = len(videos) > 1
left, right = st.columns([2, 3])

with left:
    if multi:
        tabs = st.tabs([f"V{i}" for i in range(1, len(videos) + 1)])
        for i, (tab, v) in enumerate(zip(tabs, videos), 1):
            with tab:
                st.video(f"https://www.youtube.com/watch?v={v.video_id}")
                st.caption(f"**V{i}** · {v.title}")
    else:
        st.video(f"https://www.youtube.com/watch?v={videos[0].video_id}")
        st.caption(videos[0].title)

    st.caption("Suggested questions")
    suggestions = (
        ["Compare what these videos say", "Summarize each video", "What do they agree on?"]
        if multi
        else ["Summarize the key points", "What is this video about?", "What examples are given?"]
    )
    picked = None
    for s in suggestions:
        if st.button(s, key=s, use_container_width=True):
            picked = s


def render_meta(msg):
    """Under an assistant message: how it was answered, and its sources."""
    if msg.get("scope") == "whole_video":
        st.caption("📜 Answered from the full transcript")
        return
    if not msg.get("sources"):
        return
    with st.expander("Sources"):
        if msg.get("search_query"):
            st.caption(f"Searched for: {msg['search_query']}")
        for src in msg["sources"]:
            link = f"https://youtu.be/{src['video_id']}?t={src['start']}"
            label = f"{src['title']} · {fmt_time(src['start'])}" if msg.get("multi") else fmt_time(src["start"])
            st.markdown(f"**[{label}]({link})** — {src['text'][:300]}…")


with right:
    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_meta(m)

    question = st.chat_input("Ask something about the video…") or picked
    if question:
        history = list(ss.messages)  # earlier turns, for follow-up questions
        ss.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            msg = {"role": "assistant", "content": "", "sources": [], "multi": multi}
            text = ""
            try:
                with st.spinner("Thinking…"):
                    answer = ask(videos, question, history, k=k)
                for piece in answer.stream:
                    text += piece
                    placeholder.markdown(text + "▌")
                titles = {v.video_id: v.title for v in videos}
                msg.update(
                    content=linkify(text, videos) or "_(No answer returned.)_",
                    scope=answer.scope,
                    search_query=answer.search_query,
                    sources=[
                        {
                            "video_id": d.metadata["video_id"],
                            "title": titles.get(d.metadata["video_id"], ""),
                            "start": d.metadata["start"],
                            "text": d.page_content,
                        }
                        for d in answer.docs
                    ],
                )
            except Exception as e:
                msg["content"] = (linkify(text, videos) + "\n\n" if text else "") + f"Something went wrong: {e}"
            placeholder.markdown(msg["content"])
            render_meta(msg)
        ss.messages.append(msg)
