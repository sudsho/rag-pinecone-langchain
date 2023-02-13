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
if st.button("ask") and q.strip():
    with st.spinner("thinking..."):
        r = requests.post(f"{API_URL}/ask", json={"question": q, "namespace": namespace})
        if r.ok:
            data = r.json()
            st.session_state["history"].append((q, data))
        else:
            st.error(r.text)

for question, data in reversed(st.session_state["history"]):
    st.markdown(f"**Q:** {question}")
    st.markdown(f"**A:** {data['answer']}")
    if data.get("sources"):
        with st.expander("sources"):
            for s in data["sources"]:
                st.write(s)
