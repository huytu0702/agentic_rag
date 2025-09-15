### Retrieval Grader

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from config import llm


class GradeDocuments(BaseModel):
    """Binary score for relevance check on a retrieved text document."""

    binary_score: str = Field(
        description="Document is relevant to the question, 'yes' or 'no'"
    )


# LLM with structured output
structured_llm_doc_grader = llm.with_structured_output(GradeDocuments)

# Doc grader instructions
doc_grader_instructions = """
You are a grader assessing relevance of a retrieved text to a user question.

If the text contains keywords or semantic meaning related to the question, grade it as relevant.

Give a binary score 'yes' or 'no' to indicate whether the text is relevant to the question.
"""

# Grader prompt
doc_grader_prompt = "Here is the retrieved text: \n\n {document} \n\n Here is the user question: \n\n {question}"


def grade_text_document(document_text: str, question: str) -> str:
    """Return 'yes' if relevant, else 'no'."""
    prompt = doc_grader_prompt.format(document=document_text, question=question)
    score = structured_llm_doc_grader.invoke(
        [SystemMessage(content=doc_grader_instructions)]
        + [HumanMessage(content=prompt)]
    )
    return getattr(score, "binary_score", "no")
