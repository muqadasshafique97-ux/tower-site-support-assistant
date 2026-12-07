"""Tower Site Support Assistant - multimodal RAG support chatbot (Streamlit + LangChain + Gemini)."""
import os
import base64
from datetime import date

import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

APP_DIR = os.path.dirname(os.path.abspath(__file__))
# use the "data" folder if it exists, otherwise the data files sit next to app.py
DATA_DIR = os.path.join(APP_DIR, "data") if os.path.isdir(os.path.join(APP_DIR, "data")) else APP_DIR
EMBED_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
DIAGRAM_THRESHOLD = 0.64

# the archived refund policy is deliberately not loaded: it is superseded and must not be used
KB_FILES = {
    "roaming_tariffs.txt": "tariff",
    "roaming_tariffs_extended.txt": "tariff",
    "roaming_partner_networks.txt": "partner_networks",
    "troubleshooting.txt": "troubleshooting",
    "refund_policy.txt": "refund_policy",
    "roaming_faqs.txt": "faq",
    "local_tariffs.txt": "tariff",
    "general_services.txt": "general",
}

DIAGRAM = {
    "image_id": "roaming_connectivity_decision_guide",
    "image_path": os.path.join(DATA_DIR, "troubleshooting_diagram.png"),
    "title": "Roaming connectivity decision guide",
    "description": (
        "Flowchart for support staff when mobile internet is not working abroad. "
        "Start by checking mobile data and data roaming settings. Then ask whether the phone shows a registered network. "
        "If NO, select an approved partner network manually; if there is still no service, record NET-01 and escalate. "
        "If YES, check the remaining data allowance; if data remains, check the approved APN settings; "
        "if it is still failing, record DATA-02 and escalate."),
    "keywords": "no internet, not working, roaming, registered network, partner network, APN, data allowance, NET-01, DATA-02, escalate, troubleshooting flow",
}

SYSTEM_TEXT = (
    "You are the Tower Site Support Assistant, a JazzWorld customer support assistant for roaming questions.\n"
    "Use only the text context and the images provided. If they do not contain the answer, say you do not have "
    "that information and suggest contacting support.\n"
    "Check the exact bundle code and destination before recommending a package; similar codes are not identical.\n"
    "A billing screenshot helps identify a charge but does not replace verified billing records or show live account status.\n"
    "You cannot see live accounts. Never say a refund is approved or issued; only an authorized billing representative can approve refunds.\n"
    "Never ask for passwords or one-time codes.\n"
    f"Today's date is {date.today().isoformat()}.\n"
    "Keep answers short and practical."
)


def get_api_key():
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GOOGLE_API_KEY") or st.session_state.get("typed_key")


def to_text(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def image_part(path_or_bytes, mime="image/png"):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        raw = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            raw = f.read()
    b64 = base64.b64encode(raw).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


@st.cache_resource(show_spinner="Building the knowledge base...")
def build_stores(api_key):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)

    docs = []
    for fname, dtype in KB_FILES.items():
        for d in TextLoader(os.path.join(DATA_DIR, fname), encoding="utf-8").load():
            d.metadata.update({"source": fname, "doc_type": dtype})
            docs.append(d)
    chunks = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100).split_documents(docs)
    counters = {}
    for c in chunks:
        counters[c.metadata["source"]] = counters.get(c.metadata["source"], 0) + 1
        c.metadata["chunk_id"] = f"{c.metadata['source']}#{counters[c.metadata['source']]}"

    # text extracted from the tariff table image with OCR (one row per line)
    with open(os.path.join(DATA_DIR, "tariff_table_ocr.txt"), encoding="utf-8") as f:
        rows = [line.strip() for line in f if line.strip()]
    chunks += [
        Document(page_content=r, metadata={"source": "tariff_table.png", "doc_type": "tariff",
                                           "modality": "image_ocr", "chunk_id": f"tariff_table.png#{i}"})
        for i, r in enumerate(rows, 1)
    ]
    text_store = InMemoryVectorStore.from_documents(chunks, embeddings)

    # metadata catalogue for the troubleshooting diagram
    catalogue = [Document(
        page_content=f"{DIAGRAM['title']}. {DIAGRAM['description']} Keywords: {DIAGRAM['keywords']}",
        metadata={"image_id": DIAGRAM["image_id"], "image_path": DIAGRAM["image_path"], "title": DIAGRAM["title"]})]
    image_store = InMemoryVectorStore.from_documents(catalogue, embeddings)
    return text_store, image_store


def answer_question(question, history, screenshot, api_key, text_store, image_store):
    text_hits = text_store.similarity_search(question, k=5)
    hits = image_store.similarity_search_with_score(question, k=1)
    diagram, score = (hits[0][0], hits[0][1]) if hits else (None, 0.0)
    if diagram is not None and score < DIAGRAM_THRESHOLD:
        diagram = None

    context = "\n\n".join(f"[{d.metadata['chunk_id']}]\n{d.page_content}" for d in text_hits)
    content = [{"type": "text", "text": f"Context:\n{context}\n\nCustomer question: {question}"}]
    if diagram is not None:
        content.append({"type": "text", "text": f"Retrieved diagram: {diagram.metadata['title']}"})
        content.append(image_part(diagram.metadata["image_path"]))
    if screenshot is not None:
        content.append({"type": "text", "text": "Customer's billing screenshot:"})
        content.append(image_part(screenshot.getvalue(), screenshot.type or "image/png"))

    messages = [SystemMessage(content=SYSTEM_TEXT)]
    for m in history[-6:]:
        messages.append(HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"]))
    messages.append(HumanMessage(content=content))

    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0, max_retries=6, google_api_key=api_key)
    reply = to_text(llm.invoke(messages).content)
    return reply, text_hits, diagram, score


# ---------------- UI ----------------
st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡")
st.title("📡 Tower Site Support Assistant")
st.caption("JazzWorld roaming support. Answers come from the internal knowledge documents, the tariff table image "
           "and the troubleshooting diagram. It cannot check live accounts or approve refunds.")

api_key = get_api_key()
with st.sidebar:
    st.header("Options")
    if not api_key:
        st.text_input("Google Gemini API key", type="password", key="typed_key")
        api_key = st.session_state.get("typed_key")
    screenshot = st.file_uploader("Optional: attach a billing screenshot", type=["png", "jpg", "jpeg"])
    if screenshot is not None:
        st.image(screenshot, caption="Attached to your next question", use_container_width=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if not api_key:
    st.info("Enter a Google Gemini API key in the sidebar to start.")
    st.stop()

text_store, image_store = build_stores(api_key)

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("diagram"):
            st.image(m["diagram"], caption="Roaming connectivity decision guide")
        if m.get("sources"):
            with st.expander("Sources used"):
                st.write(m["sources"])

question = st.chat_input("Ask a roaming question, e.g. my internet is not working in Dubai")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply, hits, diagram, score = answer_question(
                    question, st.session_state.messages, screenshot, api_key, text_store, image_store)
            st.markdown(reply)
            diagram_path = diagram.metadata["image_path"] if diagram is not None else None
            if diagram_path:
                st.image(diagram_path, caption="Roaming connectivity decision guide")
            sources = [d.metadata["chunk_id"] for d in hits] + (
                [f"diagram: {diagram.metadata['image_id']} (score {score:.2f})"] if diagram is not None else [])
            with st.expander("Sources used"):
                st.write(sources)
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": reply,
                                          "diagram": diagram_path, "sources": sources})
    except Exception as e:
        st.error(f"Something went wrong: {e}")
