import uuid

import requests
import streamlit as st

BADGE = {"high": "🟢 High confidence", "medium": "🟡 Medium confidence", "low": "🔴 Low confidence",
         "refused": "⚪ Not found in the sources", "blocked": "⛔ Blocked for safety", "failed": "⚠️ Could not answer"}

st.set_page_config(page_title="Week 2 RAG assistant", page_icon="🔎")
st.title("🔎 Week 2 RAG assistant")

# ---------- sidebar: settings ----------
api = st.sidebar.text_input("API address", "http://localhost:8000")
mode = st.sidebar.radio("Ask about", ["Documents", "Database (SQL)", "An image"])
if "session_id" not in st.session_state or st.sidebar.button("New conversation"):
    st.session_state.session_id = uuid.uuid4().hex[:12]           # memory is kept per session id
    st.session_state.history = []
st.sidebar.caption(f"Session: {st.session_state.session_id}")


def call(endpoint: str, **kwargs) -> dict:
    # POST to the API; show a readable error instead of a crash
    try:
        r = requests.post(f"{api}{endpoint}", timeout=300, **kwargs)
        if r.ok:
            return r.json()
        st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")
    except requests.RequestException as e:
        st.error(f"API not reachable at {api}: {e}")
    return None


def show_answer(item: dict, i: int):
    # One assistant turn: answer, confidence, details, feedback buttons
    res = item["result"]
    st.markdown(res["answer"])
    band = res.get("confidence", {}).get("band", "")
    value = res.get("confidence", {}).get("value")
    st.caption(BADGE.get(band, band) + (f" ({value:.2f})" if value is not None else ""))
    if res.get("rows"):
        st.dataframe([dict(zip(res["columns"], r)) for r in res["rows"]])
    with st.expander("Details"):
        if res.get("rewritten") and res["rewritten"] != item["question"]:
            st.write(f"Understood as: *{res['rewritten']}*")
        if res.get("sql"):
            st.code(res["sql"], language="sql")
        for s in res.get("sources", []):
            page = f", page {s['page']}" if s.get("page") else ""
            st.write(f"[{s['n']}] {s['source']}{page}")
        for img in res.get("similar_images", []):
            st.write(f"Similar image: {img['source']} (score {img['score']:.2f})")
        st.json({"scores": res.get("scores"), "trace_id": res["trace_id"]}, expanded=False)
    if item.get("feedback"):
        st.caption(f"Thanks for the feedback: {item['feedback']}")
    else:
        up, down, _ = st.columns([1, 1, 8])
        for col, rating, icon in ((up, "up", "👍"), (down, "down", "👎")):
            if col.button(icon, key=f"{rating}-{i}"):
                if call("/feedback", json={"trace_id": res["trace_id"], "rating": rating}):
                    item["feedback"] = icon
                    st.rerun()


# ---------- conversation so far ----------
for i, item in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        show_answer(item, i)

# ---------- new question ----------
sid = st.session_state.session_id
if mode == "An image":
    upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"])
    question = st.text_input("Question (optional)", "What does this image show? Explain it.")
    if st.button("Ask") and upload:
        with st.spinner("Reading the image..."):
            res = call("/ask-image", data={"session_id": sid, "question": question},
                       files={"image": (upload.name, upload.getvalue(), upload.type)})
        if res:
            st.session_state.history.append({"question": f"🖼 {upload.name}: {question}", "result": res})
            st.rerun()
else:
    question = st.chat_input("Ask a question")
    if question:
        endpoint = "/ask" if mode == "Documents" else "/ask-sql"
        with st.spinner("Thinking..."):
            res = call(endpoint, json={"session_id": sid, "question": question})
        if res:
            st.session_state.history.append({"question": question, "result": res})
            st.rerun()

# Run from src/, with the API already running:  streamlit run deployment/ui.py