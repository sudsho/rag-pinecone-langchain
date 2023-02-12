"""prompt templates for the RAG chain."""
from langchain.prompts import PromptTemplate


QA_PROMPT_TEMPLATE = """Use the context below to answer the question.
If you cannot find the answer in the context, say "I don't know" -- do not make things up.

Context:
{context}

Question: {question}
Answer (in plain prose, cite the page number when you can):"""


QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)
