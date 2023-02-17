"""streamlit UI for chatting with an uploaded PDF."""
import os

import requests
import streamlit as st


API_URL = os.environ.get("API_URL", "http://localhost:8000")


st.set_page_config(page_title="rag-pdf", layout="wide")
st.title("rag over PDFs")
st.caption("upload a PDF, then ask questions. answers come from the doc.")


with st.sidebar:
    st.header("upload")
    namespace = st.text_input("namespace", value="default")
    pdf = st.file_uploader("PDF", type=["pdf"])
    if st.button("ingest", disabled=pdf is None):
        with st.spinner("uploading + indexing..."):
            files = {"file": (pdf.name, pdf.getvalue(), "application/pdf")}
            r = requests.post(f"{API_URL}/upload", files=files, data={"namespace": namespace})
            if r.ok:
                st.success(r.json())
            else:
                st.error(r.text)


if "history" not in st.session_state:
    st.session_state["history"] = []

q = st.text_input("ask a question about the doc")
col_a, col_b = st.columns(2)
with col_a:
    use_stream = st.checkbox("stream tokens", value=True)
with col_b:
    k = st.slider("top k", min_value=1, max_value=10, value=4)

if st.button("ask") and q.strip():
    payload = {"question": q, "namespace": namespace, "k": k}
    if use_stream:
        placeholder = st.empty()
        acc = ""
        with requests.post(f"{API_URL}/ask_stream", json=payload, stream=True) as r:
            for token in r.iter_content(decode_unicode=True):
                if token:
                    acc += token
                    placeholder.markdown(f"**A:** {acc}")
        st.session_state["history"].append((q, {"answer": acc, "sources": []}))
    else:
        with st.spinner("thinking..."):
            r = requests.post(f"{API_URL}/ask", json=payload)
            if r.ok:
                data = r.json()
                st.session_state["history"].append((q, data))
            else:
                st.error(r.text)

st.markdown("---")
for question, data in reversed(st.session_state["history"]):
    st.markdown(f"**Q:** {question}")
    st.markdown(f"**A:** {data['answer']}")
    if data.get("sources"):
        with st.expander(f"sources ({len(data['sources'])})"):
            for s in data["sources"]:
                st.write(f"page {s.get('page')} -- {s.get('source')}")
                st.caption(s.get("snippet", ""))
