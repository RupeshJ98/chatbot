# app.py
import os, io, json, time, hashlib, datetime as dt
import streamlit as st
from typing import List, Dict, Any
from dotenv import load_dotenv
from html import escape
import requests
from streamlit_javascript import st_javascript  # Ensure this package is installed

# ---- LangChain & RAG bits ----
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from tavily import TavilyClient

# ---- OpenAI-compatible client (NVIDIA Integrate) ----
from openai import OpenAI

load_dotenv()

# ----APIs and their keys and model defaults------
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")  # set in .env or Streamlit secrets
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "mistralai/mistral-nemotron")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", st.secrets.get("TAVILY_API_KEY", ""))
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

# Default Configurations for RAG
RAG_TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.15"))
CHAT_TEMPERATURE = float(os.getenv("CHAT_TEMPERATURE", "0.4"))

CHAT_MODES = {
    "Friendly": "You are a friendly and helpful assistant who always provides clear and concise answers to user questions.",
    "Professional": "You are a professional and concise assistant who provides accurate and direct answers.",
    "Creative": "You are a creative and imaginative assistant who provides engaging and thoughtful responses.",
    "Concise": "You are a concise and direct assistant who provides brief and to-the-point answers.",
}

# =========================
# LLM Client (with streaming)
# =========================
class LlamaClient:
    def __init__(self, api_key: str, base_url: str, model: str):
        if not api_key:
            raise RuntimeError("NVIDIA_API_KEY is not set.")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def invoke(self, messages: List[Dict[str, str]], temperature=0.3, top_p=1.0, max_tokens=1024) -> str:
        # Convert messages to OpenAI ChatCompletionMessageParam format
        formatted_messages = []
        for msg in messages:
            if msg["role"] == "system":
                formatted_messages.append({"role": "system", "content": msg["content"]})
            elif msg["role"] == "user":
                formatted_messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                formatted_messages.append({"role": "assistant", "content": msg["content"]})
            # Add more roles if needed

        resp = self.client.chat.completions.create(
            model=self.model, messages=formatted_messages,
            temperature=temperature, top_p=top_p, max_tokens=max_tokens
        )
        return resp.choices[0].message.content or ""

    def stream(self, messages: List[Dict[str, str]], temperature=0.3, top_p=1.0, max_tokens=1024):
        # Convert messages to OpenAI ChatCompletionMessageParam format
        formatted_messages = []
        for msg in messages:
            if msg["role"] == "system":
                formatted_messages.append({"role": "system", "content": msg["content"]})
            elif msg["role"] == "user":
                formatted_messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                formatted_messages.append({"role": "assistant", "content": msg["content"]})
            # Add more roles if needed

        stream = self.client.chat.completions.create(
            model=self.model, messages=formatted_messages,
            temperature=temperature, top_p=top_p, max_tokens=max_tokens, stream=True
        )
        for chunk in stream:
            if hasattr(chunk.choices[0].delta, "content") and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

# Single global client (reused)
@st.cache_resource
def get_llm():
    return LlamaClient(
        api_key=st.secrets.get("NVIDIA_API_KEY", NVIDIA_API_KEY),
        base_url=st.secrets.get("NVIDIA_BASE_URL", NVIDIA_BASE_URL),
        model=st.secrets.get("NVIDIA_MODEL", NVIDIA_MODEL),
    )

# =========================
# Embeddings & Vector DB
# =========================
@st.cache_resource
def get_embeddings():
    # Default: light, widely available model
    return HuggingFaceEmbeddings()  

def file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()

@st.cache_resource
def build_pdf_store(files_payload: List[Dict[str, Any]]):
    """files_payload: list of dicts [{'name':..., 'bytes':...}]"""
    loader_docs = []
    for idx, item in enumerate(files_payload):
        tmp_path = f".tmp_{idx}.pdf"
        with open(tmp_path, "wb") as f:
            f.write(item["bytes"])
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        # attach file name metadata for citation
        for d in docs:
            d.metadata["filename"] = item["name"]
        loader_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=120,
        separators=["\n\n", "\n", " ", ""]
    )
    splits = splitter.split_documents(loader_docs)

    vectordb = FAISS.from_documents(splits, get_embeddings())
    return vectordb

def get_retriever(vdb):
    # MMR for diversity; increase fetch_k for larger corpora
    return vdb.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 40, "lambda_mult": 0.5})

# =========================
# RAG Utilities
# =========================
def highlight_and_score_chunks(query: str, docs: List, emb_model, top_k=3):
    """Developer aid; uses correct doc embedding call."""
    q_emb = emb_model.embed_query(query)
    contents = [d.page_content for d in docs[:top_k]]
    d_embs = emb_model.embed_documents(contents)

    # cosine similarity
    import numpy as np
    qv = np.array(q_emb).reshape(1, -1)
    dv = np.array(d_embs)
    # normalized cosine
    qn = qv / (np.linalg.norm(qv, axis=1, keepdims=True) + 1e-12)
    dn = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-12)
    sims = (qn @ dn.T).ravel()

    out = []
    for i, (doc, score) in enumerate(zip(docs, sims)):
        text = doc.page_content[:800]
        out.append({
            "rank": i + 1,
            "score": float(round(score, 3)),
            "content_preview": text,
            "meta": {"page": doc.metadata.get("page"), "file": doc.metadata.get("filename")}
        })
    return out

def build_rag_prompt(query: str, context_blocks: List[Dict[str, Any]], tavily_results: List[str] = None) -> List[Dict[str, str]]:
    """
    Enhanced prompt: Use CONTEXT (PDF chunks) and WEB (from Tavily) to answer.
    Always return valid minified JSON with keys: answer (string), sources (list of {file, page, url}).
    """
    sys = (
        "You are a careful research assistant. Use the CONTEXT (from PDFs) and WEB (from Tavily search) to answer the user's question as helpfully as possible. "
        "If the answer is not in context or web, reply exactly: \"I couldn't find that information in the provided sources.\" "
        "Always return valid minified JSON with keys: answer (string), sources (list of {file, page, url}). "
        "Do not include any additional keys. Do not add notes."
    )
    ctx_text = []
    for b in context_blocks:
        src = f"[source: {b['file']} | page {b['page']}]"
        ctx_text.append(src + "\n" + b["text"])
    ctx_joined = "\n\n".join(ctx_text[:6])  # limit context size

    web_text = ""
    if tavily_results:
        web_text = "\n\nWEB:\n" + "\n".join(tavily_results[:3])

    user = (
        f"CONTEXT:\n{ctx_joined}\n{web_text}\n\n"
        f"QUESTION:\n{query}\n\n"
        "Return JSON now:"
    )
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

def parse_rag_json(raw: str) -> Dict[str, Any]:
    # Simple, robust JSON repair attempt
    try:
        return json.loads(raw)
    except Exception:
        # second try: extract between first '{' and last '}'
        if "{" in raw and "}" in raw:
            try:
                raw = raw[raw.find("{"): raw.rfind("}") + 1]
                return json.loads(raw)
            except Exception:
                pass
    return {"answer": "I couldn't parse the model output.", "sources": []}

# =========================
# Schedule (lightweight)
# =========================
def extract_event(user_text: str, llm: LlamaClient) -> Dict[str, Any]:
    sys = (
        "You extract meeting details and return strict JSON with keys: "
        "summary (string), description (string), start_iso (ISO 8601), end_iso (ISO 8601). "
        "If any field is missing, guess reasonably. Output only minified JSON."
    )
    user = f"User request: {user_text}\nJSON:"
    raw = llm.invoke(
        [{"role":"system","content":sys},{"role":"user","content":user}],
        temperature=0.2, max_tokens=256
    )
    try:
        return json.loads(raw)
    except Exception:
        return parse_rag_json(raw)

def make_ics(event: Dict[str, Any]) -> str:
    # Minimal ICS content (no lib, portable)
    uid = hashlib.md5(json.dumps(event, sort_keys=True).encode()).hexdigest()
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//RAG App//EN",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{dt.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}",
        f"DTSTART:{dt.datetime.fromisoformat(event['start_iso']).strftime('%Y%m%dT%H%M%S')}",
        f"DTEND:{dt.datetime.fromisoformat(event['end_iso']).strftime('%Y%m%dT%H%M%S')}",
        f"SUMMARY:{event['summary']}",
        f"DESCRIPTION:{event.get('description','')}",
        "END:VEVENT",
        "END:VCALENDAR"
    ]
    return "\n".join(lines)

# =========================
# Location Utilities
# =========================
def get_user_location() -> Dict[str, Any]:
    """Try GPS first; else IP fallback."""
    gps = st_javascript(
        """
        navigator.geolocation.getCurrentPosition(
            (loc) => {
                window.parent.postMessage({lat: loc.coords.latitude, lon: loc.coords.longitude}, "*");
            },
            (_) => {
                window.parent.postMessage({error: true}, "*");
            }
        );
        """,
        key="get_location_js",
    )
    if gps and "lat" in gps and "lon" in gps:
        return gps
    try:
        data = requests.get("https://ipinfo.io/json", timeout=3).json()
        lat, lon = map(float, data.get("loc", "0,0").split(","))
        return {
            "lat": lat, "lon": lon,
            "city": data.get("city"), "region": data.get("region"), "country": data.get("country")
        }
    except Exception:
        return {"error": True}

# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Clean RAG Assistant", page_icon="🤖", layout="wide")

# =========================
# Custom CSS Theme
# =========================
def load_custom_styles():
    st.markdown(
        """
        <style>
        /* Main App Background */
        .stApp {
            background-color: #1b1f2a;
            background-image: linear-gradient(135deg, #1b1f2a, #2a2f3d);
            color: #e0e0e0;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #232832;
        }
        .css-1d391kg, .css-1v3fvcr {  /* Sidebar headers */
            color: #f0b429 !important;
            font-weight: bold;
        }

        /* Chat Bubbles */
        .chat-bubble-user {
            background: linear-gradient(135deg, #009688, #4db6ac);
            color: white;
            padding: 10px 15px;
            border-radius: 15px;
            margin: 5px 0;
            max-width: 70%;
            align-self: flex-end;
            box-shadow: 0px 2px 5px rgba(0,0,0,0.25);
        }
        .chat-bubble-assistant {
            background: linear-gradient(135deg, #3949ab, #5c6bc0);
            color: white;
            padding: 10px 15px;
            border-radius: 15px;
            margin: 5px 0;
            max-width: 70%;
            align-self: flex-start;
            box-shadow: 0px 2px 5px rgba(0,0,0,0.25);
        }

        /* Buttons */
        button[kind="primary"] {
            background: linear-gradient(90deg, #ff7043, #ff8a65) !important;
            color: white !important;
            border-radius: 8px !important;
            font-weight: 600;
        }
        button:hover {
            filter: brightness(1.1);
        }

        /* Input box */
        .stTextInput > div > div > input {
            background-color: #2c3444;
            color: #f5f5f5;
            border-radius: 8px;
            border: 1px solid #394150;
        }

        /* Headers */
        h1, h2, h3 {
            color: #f0b429 !important;
        }

        </style>
        """, unsafe_allow_html=True
    )

# Initialize LLM client
llm = get_llm()
load_custom_styles()

# Tabs for navigation (add Welcome as first tab)
tabs = st.tabs([
    "👋 Welcome",
    "💬 Chat",
    "📄 RAG (PDF Q&A)",
    "📅 Schedule Meeting"
])

# ===== Welcome Tab =====
with tabs[0]:
    st.title("👋 Welcome to Clean RAG Assistant!")
    st.markdown("""
        <div style='font-size:1.2em;'>
        <b>Hello and welcome!</b> We’re thrilled to have you here.<br><br>
        <b>Clean RAG Assistant</b> is designed to make your workflow smoother and smarter.
        <br><br>
        <ul>
            <li><b>Chat:</b> Engage in friendly, professional, or creative conversations. Ask questions, seek advice, or just say hello!</li>
            <li><b>RAG (PDF Q&A):</b> Upload your documents and ask specific questions. Instantly get answers, summaries, or clarifications.</li>
            <li><b>Schedule Meeting:</b> Extract meeting details from text and effortlessly download a calendar event for your schedule.</li>
            <li><b>Personalized experience:</b> Enjoy a tailored interface that adapts to your needs, whether you're here for quick queries or in-depth assistance.</li>
            <li><b>Secure & Private:</b> Your data and documents are handled with care. We prioritize privacy in every interaction.</li>
            <li><b>Get Started Quickly:</b> Use the tabs above to jump into any section. Unsure where to begin? Try chatting with the assistant for tips and guidance.</li>
        </ul>
        <br>
        <b>Need help?</b> Check the Help section or start a chat to get instant support.
        <br><br>
        <i>Your feedback makes us better.</i> Feel free to share your thoughts and help shape the future of Clean RAG Assistant!
        <br><br>
        <b>Ready to explore?</b> Dive in, upload a document, or start a chat and discover what Clean RAG Assistant can do for you.
        </div>
    """, unsafe_allow_html=True)
    st.image("https://cdn.pixabay.com/photo/2017/01/31/13/14/chat-2020108_1280.png", width=300)

# Ensure chat history persists across reloads
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ===== Chat =====
with tabs[1]:
    st.title("💬 Chat")
    chat_style = st.sidebar.selectbox("Chat style", list(CHAT_MODES.keys()), index=0)

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    # Render history with styled bubbles and avatars
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <img src="https://www.hiclipart.com/free-transparent-background-png-clipart-jtbeo" style="border-radius: 50%; margin-right: 10px;">
                    <div class='chat-bubble-user'><b>You:</b> {escape(msg['content'])}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <img src="https://via.placeholder.com/40/3949ab/FFFFFF?text=A" style="border-radius: 50%; margin-right: 10px;">
                    <div class='chat-bubble-assistant'><b>Assistant:</b> {escape(msg['content'])}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    user_text = st.text_input("You:", key=f"chat_input_{len(st.session_state.chat_history)}")
    if st.button("Send") and user_text.strip():
        # Tavily search for user query
        tavily_results = []
        if TAVILY_API_KEY:
            tavily_search = tavily_client.search(user_text, max_results=3)
            tavily_results = [r['content'] for r in tavily_search['results']]

        system_prompt = CHAT_MODES.get(chat_style, CHAT_MODES["Friendly"])
        history_msgs = [{"role": "system", "content": system_prompt}]
        for h in st.session_state.chat_history[-6:]:
            history_msgs.append({"role": h["role"], "content": h["content"]})
        history_msgs.append({"role": "user", "content": user_text})

        # Add Tavily context to prompt
        if tavily_results:
            history_msgs.append({"role": "system", "content": "WEB CONTEXT:\n" + "\n".join(tavily_results)})

        st.session_state.chat_history.append({"role": "user", "content": user_text})
        ph = st.empty()
        ph.markdown("<i>Assistant is typing...</i>", unsafe_allow_html=True)

        # Stream tokens with typing dots
        answer = []
        for token in llm.stream(history_msgs, temperature=CHAT_TEMPERATURE, max_tokens=800):
            answer.append(token)
            ph.markdown(
                f"""
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <img src="https://via.placeholder.com/40/3949ab/FFFFFF?text=A" style="border-radius: 50%; margin-right: 10px;">
                    <div class='chat-bubble-assistant'><b>Assistant:</b> {escape(''.join(answer))}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        full = "".join(answer).strip()
        st.session_state.chat_history.append({"role": "assistant", "content": full})
        st.rerun()

# ===== RAG =====
with tabs[2]:
    st.title("📄 RAG: Ask about your PDFs")

    uploaded = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)
    if uploaded:
        payload = [{"name": f.name, "bytes": f.getvalue(), "hash": file_hash(f.getvalue())} for f in uploaded]
        # Use the combined hash list as cache key (immutably)
        cache_key = hashlib.sha256("".join(p["hash"] for p in payload).encode()).hexdigest()
        vectordb = build_pdf_store([{"name": p["name"], "bytes": p["bytes"]} for p in payload])  # cache_resource
        retriever = get_retriever(vectordb)
    else:
        payload = []
        vectordb = retriever = None

    q = st.text_input("Your question about the PDFs")
    if st.button("Get Answer") and q:
        if not retriever:
            st.warning("Please upload at least one PDF.")
        else:
            # Retrieve docs
            docs = retriever.get_relevant_documents(q)
            context_blocks = []
            for d in docs[:10]:
                context_blocks.append({
                    "text": d.page_content,
                    "page": d.metadata.get("page"),
                    "file": d.metadata.get("filename", "document.pdf")
                })

            # Tavily search for the question
            tavily_results = []
            if TAVILY_API_KEY:
                tavily_search = tavily_client.search(q, max_results=3)
                tavily_results = [r['content'] for r in tavily_search['results']]

            messages = build_rag_prompt(q, context_blocks, tavily_results)
            raw = llm.invoke(messages, temperature=RAG_TEMPERATURE, max_tokens=800)
            data = parse_rag_json(raw)

            # Display Answer
            st.subheader("Answer")
            st.write(data.get("answer", "(no answer)"))

            # Show Context Snippets
            if data.get("sources"):
                st.subheader("Sources")
                with st.expander("Show Sources"):
                    for s in data["sources"]:
                        file_name = s.get("file", "?")
                        page_number = s.get("page", "?")
                        st.write(f"- {file_name} — page {page_number}")
                        with st.expander(f"Context from {file_name}, page {page_number}"):
                            for block in context_blocks:
                                if block["file"] == file_name and block["page"] == page_number:
                                    st.write(block["text"])

# ===== Schedule =====
with tabs[3]:
    st.title("📅 Schedule (no Google OAuth, ICS download)")

    user_req = st.text_input("Describe your meeting (e.g., 'Team sync tomorrow 3pm for 1 hour')")
    if st.button("Extract & Create ICS") and user_req.strip():
        event = extract_event(user_req, llm)
        # Validate minimal fields
        for k in ["summary", "description", "start_iso", "end_iso"]:
            event.setdefault(k, "")
        st.json(event)

        try:
            ics_text = make_ics(event)
            st.download_button(
                "Download .ics",
                data=ics_text,
                file_name="event.ics",
                mime="text/calendar"
            )
            st.success("Add the .ics to any calendar app.")
        except Exception as e:
            st.error(f"Couldn't create ICS: {e}")
