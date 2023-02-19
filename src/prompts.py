"""prompt templates for the RAG chain."""
from langchain.prompts import PromptTemplate


QA_PROMPT_TEMPLATE = """You are a careful research assistant. Use ONLY the context below to answer.
If the answer is not in the context, say "I don't know" -- never invent or guess.
When you cite, include the page number in square brackets, e.g. [p. 3].

Context:
{context}

Question: {question}
Answer:"""


QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)
