"""prompt templates for the RAG chain."""
try:  # pragma: no cover - exercised only when langchain is installed
    from langchain.prompts import PromptTemplate
except Exception:
    # dependency free stand in supporting the two attributes the code and tests
    # rely on: .input_variables and .format(**kwargs)
    class PromptTemplate:
        def __init__(self, template, input_variables):
            self.template = template
            self.input_variables = list(input_variables)

        def format(self, **kwargs):
            return self.template.format(**kwargs)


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
