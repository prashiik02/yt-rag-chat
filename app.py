import os

import streamlit as st
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled

from rag_core import ask, build_index, extract_video_id, fmt_time

st.set_page_config(page_title="Chat with a YouTube video", page_icon="🎬", layout="wide")

# API key: Streamlit secrets, or the GOOGLE_API_KEY environment variable
if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]


@st.cache_resource(show_spinner="Fetching transcript and building index…")
def load_index(video_id: str, languages: tuple):
    return build_index(video_id, languages)  # cached: reloading the same video is instant


# ---------- Sidebar: video + settings ----------
with st.sidebar:
    st.header("🎬 Video")
    url = st.text_input("YouTube URL or ID", placeholder="https://youtu.be/pAl5tBLFPw8")
    langs = st.multiselect(
        "Transcript languages (in priority order)",
        ["hi", "en", "mr", "ta", "te", "bn"],
        default=["hi", "en"],
    )
    k = st.slider("Excerpts retrieved per question", 2, 8, 4)
    load = st.button("Load video", type="primary", use_container_width=True)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

if load and url:
    try:
        vid = extract_video_id(url)
        st.session_state.store = load_index(vid, tuple(langs))
        st.session_state.video_id = vid
        st.session_state.messages = []
    except ValueError as e:
        st.sidebar.error(str(e))
    except TranscriptsDisabled:
        st.sidebar.error("This video has captions disabled.")
    except NoTranscriptFound:
        st.sidebar.error("No transcript found in the selected languages. Try adding more.")
    except Exception as e:
        st.sidebar.error(f"Could not load video: {e}")

# ---------- Main area ----------
st.title("Chat with a YouTube video")

if "store" not in st.session_state:
    st.info("Paste a YouTube link in the sidebar and click **Load video** to begin.")
    st.stop()

vid = st.session_state.video_id
left, right = st.columns([2, 3])

with left:
    st.video(f"https://www.youtube.com/watch?v={vid}")
    st.caption("Suggested questions")
    suggestions = ["What is this video about?", "Summarize the key points", "What examples are given?"]
    picked = None
    for s in suggestions:
        if st.button(s, key=s, use_container_width=True):
            picked = s

with right:
    st.session_state.setdefault("messages", [])

    def render_sources(sources):
        with st.expander("Sources"):
            for src in sources:
                link = f"https://youtu.be/{vid}?t={src['start']}"
                st.markdown(f"**[{fmt_time(src['start'])}]({link})** — {src['text'][:300]}…")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    question = st.chat_input("Ask something about the video…") or picked
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer, docs = ask(st.session_state.store, question, k=k)
                except Exception as e:
                    answer, docs = f"Something went wrong: {e}", []
            st.markdown(answer)
            sources = [{"start": d.metadata["start"], "text": d.page_content} for d in docs]
            if sources:
                render_sources(sources)
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
