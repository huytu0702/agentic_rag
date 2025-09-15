from langgraph.graph import END, StateGraph, START
from typing import TypedDict, List, Dict, Any, Annotated, Optional
import operator
import os
import json
from datetime import datetime
from dotenv import load_dotenv
from rag_chain import MultimodalRAGChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from web_search_tool import web_search_tool
from router import structured_llm_router, router_instructions
from answer_grader import structured_llm_answer_grader, answer_grader_instructions
from hallucination_grader import (
    structured_llm_hallucination_grader,
    hallucination_grader_instructions,
)
from generate import rag_prompt, llm_generate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from hallucination_grader import hallucination_grader_prompt
from answer_grader import answer_grader_prompt

# Load environment variables
load_dotenv()


class GraphState(TypedDict):
    """
    Graph state holds the evolving context across nodes.
    """

    question: str  # User question
    generation: str  # Final (or intermediate) generation text
    web_search: str  # "Yes" or "No" to indicate including web search
    max_retries: int  # Max number of retries for answer generation
    answers: int  # Number of answers generated
    loop_step: Annotated[int, operator.add]
    documents: List[Document]  # Textual documents (e.g., web results)
    retrieved_images: List[Dict[str, Any]]  # Retrieved image entries from vectorstore
    web_results: List[Dict[str, Any]]  # Web search results with metadata for citations


RAG_CHAIN_INSTANCE: Optional[MultimodalRAGChain] = None


def _get_rag_chain() -> MultimodalRAGChain:
    global RAG_CHAIN_INSTANCE
    if RAG_CHAIN_INSTANCE is None:
        RAG_CHAIN_INSTANCE = MultimodalRAGChain()
    return RAG_CHAIN_INSTANCE


### Nodes
def retrieve(state: GraphState):
    """
    Retrieve documents from vectorstore

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, documents, that contains retrieved documents
    """
    print("---RETRIEVE---")
    question = state["question"]
    documents: List[Document] = state.get("documents", []) or []

    rag_chain = _get_rag_chain()
    # Retrieve relevant images from vector store
    retrieved_images = rag_chain.retrieve_relevant_images(question, top_k=3)

    # Keep existing textual docs unchanged; store images separately
    return {"documents": documents, "retrieved_images": retrieved_images}


def generate(state: GraphState):
    """
    Generate answer using RAG on retrieved documents

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, generation, that contains LLM generation
    """
    print("---GENERATE---")
    question = state["question"]
    documents: List[Document] = state.get("documents", []) or []
    retrieved_images: List[Dict[str, Any]] = state.get("retrieved_images", []) or []

    # Aggregate textual context (e.g., from web search)
    text_context = "\n\n".join(
        [doc.page_content for doc in documents if getattr(doc, "page_content", None)]
    )

    rag_chain = _get_rag_chain()

    # If we have images, use multimodal Gemini analysis with optional extra text context
    if retrieved_images:
        generation_text = rag_chain.analyze_images_with_gemini(
            query=question, images=retrieved_images, extra_context=text_context
        )
    else:
        # Fallback to text-only RAG using generation LLM
        formatted_prompt = rag_prompt.format(question=question, context=text_context)
        response = llm_generate.invoke([HumanMessage(content=formatted_prompt)])
        generation_text = getattr(response, "content", str(response))

    loop_step = state.get("loop_step", 0)
    return {"generation": generation_text, "loop_step": loop_step + 1}


def grade_documents(state: GraphState):
    """
    Determines whether the retrieved documents are relevant to the question
    If any document is not relevant, we will set a flag to run web search

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Filtered out irrelevant documents and updated web_search state
    """
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION (LLM ROUTER)---")

    question = state["question"]
    retrieved_images: List[Dict[str, Any]] = state.get("retrieved_images", []) or []

    # If nothing was retrieved, fall back to web search directly
    if not retrieved_images:
        return {"retrieved_images": retrieved_images, "web_search": "Yes"}

    # Compute simple retrieval metrics to bias decisions toward vectorstore when strong signals exist
    scores: List[float] = []
    pages: List[str] = []
    for img in retrieved_images:
        try:
            scores.append(float(img.get("score", 0.0)))
        except Exception:
            scores.append(0.0)
        pages.append(str(img.get("page_number", "Unknown")))

    max_score = max(scores) if scores else 0.0
    num_confident = sum(1 for s in scores if s >= 0.35)

    # Prepare an evidence-aware routing message
    retrieval_summary = (
        f"Retrieved {len(retrieved_images)} images from vectorstore. "
        f"Top scores: {sorted(scores, reverse=True)[:3]}. "
        f"Pages: {pages[:3]}"
    )
    router_user_msg = (
        f"QUESTION: {question}\n\nRETRIEVAL SUMMARY: {retrieval_summary}\n\n"
        "Decide the datasource considering the retrieved evidence."
    )

    # Use the LLM router with question + retrieval context
    source = structured_llm_router.invoke(
        [SystemMessage(content=router_instructions)]
        + [HumanMessage(content=router_user_msg)]
    )

    # Combine LLM decision with heuristic gating to avoid over-routing to websearch
    if (
        source.datasource == "vectorstore"
        or max_score >= 0.4
        or (num_confident >= 2 and max_score >= 0.35)
    ):
        web_search_flag = "No"
    else:
        web_search_flag = "Yes"

    # Keep images unchanged; generation step will consume them
    return {"retrieved_images": retrieved_images, "web_search": web_search_flag}


def web_search(state: GraphState):
    """
    Web search based based on the question

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Appended web results to documents
    """

    print("---WEB SEARCH---")
    question = state["question"]
    documents: List[Document] = state.get("documents", []) or []
    web_results: List[Dict[str, Any]] = state.get("web_results", []) or []

    # Web search
    docs = web_search_tool.invoke({"query": question})

    # Add each result as its own Document with metadata and collect for citations
    existing_urls = {wr.get("url") for wr in web_results if wr.get("url")}
    for d in docs:
        content = d.get("content", "")
        url = d.get("url", "")
        title = d.get("title") or url
        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata={"source": "web", "url": url, "title": title},
                )
            )
        if url and url not in existing_urls:
            web_results.append({"url": url, "title": title})
            existing_urls.add(url)

    return {"documents": documents, "web_results": web_results}


### Edges


def route_question(state: GraphState):
    """
    Route question to web search or RAG

    Args:
        state (dict): The current graph state

    Returns:
        str: Next node to call
    """

    print("---ROUTE QUESTION---")
    source = structured_llm_router.invoke(
        [SystemMessage(content=router_instructions)]
        + [HumanMessage(content=state["question"])]
    )
    if source.datasource == "websearch":
        print("---ROUTE QUESTION TO WEB SEARCH---")
        return "websearch"
    elif source.datasource == "vectorstore":
        print("---ROUTE QUESTION TO RAG---")
        return "vectorstore"


def decide_to_generate(state: GraphState):
    """
    Determines whether to generate an answer, or add web search

    Args:
        state (dict): The current graph state

    Returns:
        str: Binary decision for next node to call
    """

    print("---ASSESS GRADED DOCUMENTS---")
    web_search = state["web_search"]

    if web_search == "Yes":
        # All documents have been filtered check_relevance
        # We will re-generate a new query
        print(
            "---DECISION: NOT ALL DOCUMENTS ARE RELEVANT TO QUESTION, INCLUDE WEB SEARCH---"
        )
        return "websearch"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"


def grade_generation_v_documents_and_question(state: GraphState):
    """
    Determines whether the generation is grounded in the document and answers question

    Args:
        state (dict): The current graph state

    Returns:
        str: Decision for next node to call
    """

    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    documents: List[Document] = state.get("documents", []) or []
    generation_value = state.get("generation", "")
    max_retries = state.get("max_retries", 2)  # Default to 2 if not provided

    # Prepare plain text for graders
    documents_text = "\n\n".join(
        [doc.page_content for doc in documents if getattr(doc, "page_content", None)]
    )
    generation_text = (
        generation_value.content
        if hasattr(generation_value, "content")
        else str(generation_value)
    )

    hallucination_grader_prompt_formatted = hallucination_grader_prompt.format(
        documents=documents_text, generation=generation_text
    )
    score = structured_llm_hallucination_grader.invoke(
        [SystemMessage(content=hallucination_grader_instructions)]
        + [HumanMessage(content=hallucination_grader_prompt_formatted)]
    )
    grade = score.binary_score

    # Check hallucination
    if grade == "yes":
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        # Check question-answering
        print("---GRADE GENERATION vs QUESTION---")
        # Test using question and generation from above
        answer_grader_prompt_formatted = answer_grader_prompt.format(
            question=question, generation=generation_text
        )
        score = structured_llm_answer_grader.invoke(
            [SystemMessage(content=answer_grader_instructions)]
            + [HumanMessage(content=answer_grader_prompt_formatted)]
        )
        grade = score.binary_score
        if grade == "yes":
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        elif state["loop_step"] <= max_retries:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
        else:
            print("---DECISION: MAX RETRIES REACHED---")
            return "max retries"
    elif state["loop_step"] <= max_retries:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"
    else:
        print("---DECISION: MAX RETRIES REACHED---")
        return "max retries"


workflow = StateGraph(GraphState)

# Define the nodes
workflow.add_node("websearch", web_search)  # web search
workflow.add_node("retrieve", retrieve)  # retrieve
workflow.add_node("grade_documents", grade_documents)  # grade documents
workflow.add_node("generate", generate)  # generatae

# Build graph
workflow.set_conditional_entry_point(
    route_question,
    {
        "websearch": "websearch",
        "vectorstore": "retrieve",
    },
)
workflow.add_edge("websearch", "generate")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "websearch": "websearch",
        "generate": "generate",
    },
)
workflow.add_conditional_edges(
    "generate",
    grade_generation_v_documents_and_question,
    {
        "not supported": "generate",
        "useful": END,
        "not useful": "websearch",
        "max retries": END,
    },
)

# Compile
app = workflow.compile()


def run_graph(question: str) -> Dict[str, Any]:
    """Run the compiled graph for a single question and return a structured result."""
    print("=== RUN GRAPH ===")
    initial_state: GraphState = {
        "question": question,
        "generation": "",
        "web_search": "No",
        "max_retries": 2,
        "answers": 0,
        "loop_step": 0,
        "documents": [],
        "retrieved_images": [],
        "web_results": [],
    }

    final_state: GraphState = app.invoke(initial_state)  # type: ignore

    # Prepare outputs
    answer_text = final_state.get("generation", "")
    if hasattr(answer_text, "content"):
        answer_text = answer_text.content  # type: ignore
    answer_text = str(answer_text)

    retrieved_images = final_state.get("retrieved_images", []) or []
    documents = final_state.get("documents", []) or []
    web_results = final_state.get("web_results", []) or []

    # Append citations for web results if any
    if web_results:
        # Deduplicate by URL preserving order
        seen = set()
        sources_lines: List[str] = []
        for idx, wr in enumerate(web_results, start=1):
            url = wr.get("url", "")
            if url and url not in seen:
                seen.add(url)
                title = wr.get("title") or url
                sources_lines.append(f"{idx}. {title} — {url}")
        if sources_lines:
            answer_text = (
                answer_text.rstrip() + "\n\nSources:\n" + "\n".join(sources_lines)
            )

    result: Dict[str, Any] = {
        "question": question,
        "answer": answer_text,
        "retrieved_images": retrieved_images,
        "web_search_used": len(web_results) > 0,
        "context_sufficient": len(retrieved_images) > 0 and len(documents) == 0,
    }
    return result
