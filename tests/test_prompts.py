"""tests for the QA prompt template."""
from src.prompts import QA_PROMPT, QA_PROMPT_TEMPLATE


def test_prompt_has_required_variables():
    assert set(QA_PROMPT.input_variables) == {"context", "question"}


def test_prompt_renders():
    rendered = QA_PROMPT.format(context="some context here", question="what is X?")
    assert "some context here" in rendered
    assert "what is X?" in rendered


def test_prompt_template_says_dont_make_up():
    # we explicitly want the model to say "I don't know" and not hallucinate.
    assert "I don't know" in QA_PROMPT_TEMPLATE
