### Router

from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from config import llm


# Data model
class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )


# LLM with structured output
structured_llm_router = llm.with_structured_output(RouteQuery)

# Prompt
router_instructions = """
You are an expert at routing a user question to a vectorstore or web search.

CONTEXT ABOUT THE VECTORSTORE:
- The vectorstore contains images (one per page) extracted from the document 'TSLA-Q1-2025-Update.pdf'.
- It covers Tesla's Q1 2025 update: automotive revenue, production & deliveries, margins, product and financial highlights, charts, and tables contained in that PDF.

ROUTING POLICY:
- If the question is likely answerable from that PDF (e.g., Tesla Q1 2025 financial metrics, automotive revenues, margins, production, deliveries, page-referenced facts), choose 'vectorstore'.
- If the question asks for current events, stock price, news after Q1 2025, comparisons beyond the PDF, or unrelated topics, choose 'websearch'.
- When uncertain, PREFER 'vectorstore' first.
"""
