"""streamlit UI for chatting with an uploaded PDF."""
import os

import streamlit as st


API_URL = os.environ.get("API_URL", "http://localhost:8000")


st.set_page_config(page_title="rag-pdf", layout="wide")
st.title("rag over PDFs")

st.write("upload a PDF and ask questions. answers come from the doc, with citations.")
