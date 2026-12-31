import json
import tempfile
import uuid
from collections.abc import Iterable
from datetime import datetime
from itertools import chain
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage
from openai import APIError

from backend.btw_handler import handle_btw
from backend.chat_models import ChatTurn, ModelsExhausted, list_chat_models
from backend.embeddings import EmbeddingError
from backend.paper_loader import load_arxiv, load_document, load_webpage
from backend.rag_graph import build_graph, chat_history
from backend.vector_store import add_paper, list_papers

st.set_page_config(page_title="Papeer", page_icon="📚", layout="centered")


@st.cache_resource
def get_graph():
    return build_graph()


SESSIONS_FILE = Path("sessions.json")
get_chat_models = st.cache_data(ttl=300, show_spinner=False)(list_chat_models)


def load_sessions() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_sessions(sessions_meta: dict) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions_meta, indent=2), encoding="utf-8")


def _serialize_state(values: dict) -> dict:
    out = {}
    for k, v in values.items():
        if k == "messages":
            out[k] = [
                {
                    "type": type(m).__name__,
                    "content": (
                        m.content[:300]
                        if isinstance(m.content, str)
                        else repr(m.content)[:300]
                    ),
                }
                for m in (v or [])
            ]
        elif k == "retrieved_docs":
            out[k] = [
                {"content": d.page_content[:300], "metadata": d.metadata}
                for d in (v or [])
            ]
        else:
            out[k] = v
    return out


def render_reply(turn: ChatTurn, chunks: Iterable[str]):
    placeholder = st.empty()
    model = turn.active
    text = ""
    try:
        stream = iter(chunks)
        with st.spinner("Working on your question…", show_time=True):
            first = next(stream, "")
        for chunk in chain([first], stream):
            if turn.active != model:
                model = turn.active
                text = ""
            text += chunk
            placeholder.markdown(text + "▌")
        placeholder.markdown(text)
        return placeholder
    except (ModelsExhausted, EmbeddingError) as exc:
        placeholder.warning(str(exc))
        st.stop()
    except APIError:
        placeholder.error("The model request failed. Check your API settings or choose another model.")
        st.stop()


def maybe_rename_session(session_id: str, first_message: str) -> None:
    if st.session_state.sessions_meta.get(session_id, {}).get("is_named"):
        return
    name = " ".join(first_message.split()[:6])[:60] or "New Session"
    st.session_state.sessions_meta[session_id]["name"] = name
    st.session_state.sessions_meta[session_id]["is_named"] = True
    save_sessions(st.session_state.sessions_meta)


def create_session() -> str:
    sid = str(uuid.uuid4())
    st.session_state.sessions_meta[sid] = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
    }
    save_sessions(st.session_state.sessions_meta)
    st.session_state.chats[sid] = []
    st.session_state.turns[sid] = 0
    return sid


def load_session_chats(session_id: str) -> list[dict]:
    config = {"configurable": {"thread_id": session_id}}
    try:
        state = graph.get_state(config)
        if not state or not state.values:
            return []
        chats = []
        turn = 0
        for msg in chat_history(state.values.get("messages", [])):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if isinstance(msg, HumanMessage):
                chats.append({"role": "user", "content": content})
            else:
                turn += 1
                chats.append({
                    "role": "assistant",
                    "content": content,
                    "turn": turn,
                    "graph_state": {},
                    "model": msg.response_metadata.get("model_caption"),
                })
        return chats
    except Exception:
        return []


def switch_session(session_id: str) -> None:
    st.session_state.active_session_id = session_id
    if session_id not in st.session_state.chats:
        st.session_state.chats[session_id] = load_session_chats(session_id)
    if session_id not in st.session_state.turns:
        turn_count = sum(1 for m in st.session_state.chats[session_id] if m["role"] == "assistant")
        st.session_state.turns[session_id] = turn_count


graph = get_graph()

# ── Bootstrap ──────────────────────────────────────────────────────────────────
if "sessions_meta" not in st.session_state:
    st.session_state.sessions_meta = load_sessions()
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "turns" not in st.session_state:
    st.session_state.turns = {}
if "active_session_id" not in st.session_state:
    if st.session_state.sessions_meta:
        latest = max(
            st.session_state.sessions_meta.values(),
            key=lambda s: s["created_at"],
        )
        switch_session(latest["id"])
    else:
        sid = create_session()
        st.session_state.active_session_id = sid

active_sid = st.session_state.active_session_id

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    if st.button("+ New Chat", use_container_width=True):
        new_sid = create_session()
        st.session_state.active_session_id = new_sid
        st.rerun()
    st.divider()
    st.markdown("## 💬 Sessions")

    sorted_sessions = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )
    for session in sorted_sessions:
        sid = session["id"]
        is_active = sid == st.session_state.active_session_id
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            session["name"],
            key=f"sess_{sid}",
            use_container_width=True,
            type=btn_type,
        ):
            if not is_active:
                switch_session(sid)
                st.rerun()

    st.divider()
    st.markdown("## 📄 Documents")

    st.caption("Google Gemini Embedding 2 processes document text and search queries.")

    # ── Section 1: File upload ─────────────────────────────────────────────────
    st.markdown("**Upload Files**")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or Markdown",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"uploader_{active_sid}",
        label_visibility="collapsed",
    )
    if st.button("Add Files", use_container_width=True, key="btn_add_files"):
        if uploaded_files:
            processed_key = f"processed_files_{active_sid}"
            if processed_key not in st.session_state:
                st.session_state[processed_key] = set()
            with st.spinner("Processing files…"):
                for f in uploaded_files:
                    if f.name in st.session_state[processed_key]:
                        st.info(f"Already loaded: {f.name}")
                        continue
                    suffix = Path(f.name).suffix
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(f.read())
                            tmp_path = tmp.name
                        docs = load_document(tmp_path)
                        for doc in docs:
                            doc.metadata["title"] = Path(f.name).stem
                        add_paper(docs, active_sid)
                        st.session_state[processed_key].add(f.name)
                        st.success(f"Added: {f.name}")
                    except Exception as e:
                        st.error(f"Failed: {f.name} — {e}")
                    finally:
                        if tmp_path:
                            Path(tmp_path).unlink(missing_ok=True)
        else:
            st.warning("No files selected.")

    # ── Section 2: Web URL loader ──────────────────────────────────────────────
    st.markdown("**Web Pages**")
    url_input = st.text_area(
        "URLs (one per line)",
        key=f"url_area_{active_sid}",
        height=80,
        label_visibility="collapsed",
        placeholder="https://example.com/paper",
    )
    if st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
        urls = [u.strip() for u in url_input.splitlines() if u.strip()]
        if urls:
            with st.spinner("Loading web pages…"):
                for url in urls:
                    try:
                        docs = load_webpage(url)
                        add_paper(docs, active_sid)
                        st.success(f"Loaded: {url[:60]}")
                    except Exception as e:
                        st.error(f"Failed: {url[:60]} — {e}")
        else:
            st.warning("Enter at least one URL.")

    # ── Section 3: ArXiv loader ────────────────────────────────────────────────
    st.markdown("**ArXiv Papers**")
    arxiv_title = st.text_input(
        "Paper title or ArXiv ID",
        key=f"arxiv_input_{active_sid}",
        label_visibility="collapsed",
        placeholder="1706.03762  or  Attention Is All You Need",
    )
    if st.button("Load ArXiv Paper", use_container_width=True, key="btn_load_arxiv"):
        if arxiv_title.strip():
            with st.spinner("Loading from ArXiv…"):
                try:
                    docs = load_arxiv(arxiv_title.strip())
                    add_paper(docs, active_sid)
                    loaded_title = docs[0].metadata.get("title") if docs else arxiv_title.strip()
                    st.success(f"Loaded: {loaded_title}")
                except Exception as e:
                    st.error(f"Failed: {e}")
        else:
            st.warning("Enter a paper title or ArXiv ID.")

    # ── Loaded Documents list ──────────────────────────────────────────────────
    st.divider()
    st.markdown("### Loaded Documents")
    try:
        doc_titles = list_papers(active_sid)
    except Exception:
        doc_titles = None
    if doc_titles is None:
        st.caption("Could not load document list — try refreshing.")
    elif doc_titles:
        for title in doc_titles:
            st.markdown(f"- {title}")
    else:
        st.caption("No documents loaded yet.")

# ── Page header ────────────────────────────────────────────────────────────────
st.title("📚 Papeer — Research Paper Assistant")
st.markdown(
    "🔍 **Ask questions** from your uploaded papers &nbsp;·&nbsp; "
    "✅ **Verify claims** against recent literature &nbsp;·&nbsp; "
    "🌐 **Search the web** for the latest findings\n\n"
    "> Upload documents in the sidebar and start chatting below."
)
st.divider()

# ── Chat display ───────────────────────────────────────────────────────────────
for msg in st.session_state.chats.get(active_sid, []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("model"):
                st.caption(msg["model"])
            with st.expander(f"📊 Graph state · turn {msg['turn']}", expanded=False):
                st.json(msg["graph_state"])

# ── Chat input ─────────────────────────────────────────────────────────────────
models = get_chat_models()
st.html("""
<style>
.st-key-composer {
    position: relative;
}
.st-key-composer [data-testid="stChatInput"] > div {
    padding: 0.9rem 0.75rem 3.25rem;
    border-radius: 1.25rem;
}
.st-key-composer [data-testid="stChatInputSubmitButton"] {
    position: absolute;
    bottom: 0.65rem;
    right: 0.85rem;
    border-radius: 50%;
}
.st-key-composer .st-key-chat_model {
    position: absolute;
    bottom: 0.45rem;
    right: 3.4rem;
    width: min(14rem, calc(100% - 4rem));
}
.st-key-chat_model [data-baseweb="select"] > div {
    background: transparent;
    border-color: transparent;
    border-radius: 1.25rem;
    font-size: 0.9rem;
}
.st-key-chat_model [data-baseweb="select"]:hover > div {
    background: color-mix(in srgb, currentColor 8%, transparent);
}
.st-key-chat_model [data-baseweb="select"],
.st-key-chat_model [data-baseweb="select"] *,
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * {
    cursor: pointer !important;
}
</style>
""")
with st.bottom:
    notice = st.container()
    with st.container(key="composer", gap=None):
        prompt = st.chat_input(
            "Ask about your papers, verify a claim, or search the web…", disabled=not models
        )
        selected = st.selectbox(
            "Chat model",
            models,
            format_func=lambda model: model.name,
            key="chat_model",
            label_visibility="collapsed",
            filter_mode=None,
            help="If a model hits its limit, the request may be sent to another listed provider.",
        )

with notice:
    if not selected:
        st.warning("No free chat models found. Check GOOGLE_API_KEY or OPENROUTER_API_KEY.")
        if st.button("Refresh models"):
            get_chat_models.clear()
            st.rerun()
    elif cooldown := selected.cooldown:
        if any(not model.cooldown for model in models):
            st.caption(f"Rate limited for {cooldown['remaining_seconds']}s. Another model will be used.")
        else:
            st.warning("All models are temporarily rate limited. Please try again later.")

if prompt:
    turn = ChatTurn(selected, models)
    is_btw = prompt.strip().lower().startswith("/btw")

    if is_btw:
        query = prompt.strip()[4:].strip()

        with st.chat_message("user"):
            st.markdown(prompt)
            st.caption("Side channel — not saved to session history.")

        with st.chat_message("assistant"):
            if not query:
                st.markdown("Please add a question after `/btw`, e.g. `/btw What is attention?`")
            else:
                render_reply(turn, handle_btw(query, turn))
                st.caption(turn.caption)
            st.caption("Side channel — not saved to session history.")

    else:
        is_first_message = len(st.session_state.chats[active_sid]) == 0

        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chats[active_sid].append({"role": "user", "content": prompt})
        st.session_state.turns[active_sid] += 1
        current_turn = st.session_state.turns[active_sid]

        if is_first_message:
            maybe_rename_session(active_sid, prompt)

        input_state = {
            "messages": [HumanMessage(content=prompt)],
            "session_id": active_sid,
            "query": prompt,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_source": None,
            "superseding_papers": [],
            "answer": None,
            "is_relevant": None,
            "rewrite_count": 0,
        }
        config = {"configurable": {"thread_id": active_sid}}

        with st.chat_message("assistant"):
            stream = graph.stream(input_state, config, context=turn, stream_mode="messages")
            placeholder = render_reply(turn, (
                chunk.content for chunk, metadata in stream
                if metadata.get("langgraph_node") == "generate_answer" and chunk.content
            ))
            final_values = graph.get_state(config).values
            response_text = final_values.get("answer") or "No response generated."
            placeholder.markdown(response_text)
            st.caption(turn.caption)
            state_snapshot = _serialize_state(final_values)

            with st.expander(f"📊 Graph state · turn {current_turn}", expanded=False):
                st.json(state_snapshot)

        st.session_state.chats[active_sid].append(
            {
                "role": "assistant",
                "content": response_text,
                "graph_state": state_snapshot,
                "model": turn.caption,
                "turn": current_turn,
            }
        )

        if is_first_message:
            st.rerun()
