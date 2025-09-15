# Project Overview

This project is a web-based, multimodal, retrieval-augmented generation (RAG) chatbot. It uses a sophisticated backend to answer user queries by retrieving relevant information from a document and then generating a response using a large language model. The frontend is a simple and intuitive chat interface.

## Technologies

**Backend:**

*   **Programming Language:** Python
*   **Framework:** FastAPI
*   **Core Libraries:**
    *   `langchain`: For building the RAG pipeline and agentic workflows.
    *   `langgraph`: For creating a flexible, agentic graph that can dynamically decide whether to use the RAG system or a web search.
    *   `qdrant-client`: For interacting with the Qdrant vector database, which stores image embeddings.
    *   `voyageai`: For creating multimodal embeddings from text queries.
    *   `langchain-google-genai`: For using Google's Gemini models for generation and analysis.
    *   `tavily-python`: For web searches.
*   **Key Files:**
    *   `api.py`: Defines the FastAPI application and its endpoints.
    *   `rag_chain.py`: Contains the core logic for the multimodal RAG chain.
    *   `graph.py`: Implements the agentic graph using LangGraph.
    *   `config.py`: Configures the language models.

**Frontend:**

*   **Technologies:** HTML, CSS, JavaScript
*   **Key Files:**
    *   `index.html`: The main HTML file for the chat interface.
    *   `styles.css`: The stylesheet for the application.
    *   `app.js`: The JavaScript file that handles user interaction and communication with the backend.

## Architecture

The application is divided into a frontend and a backend.

*   The **frontend** is a single-page application that provides a chat interface for the user. It communicates with the backend via a REST API.
*   The **backend** is a FastAPI application that exposes two main endpoints for processing user queries:
    *   `/query`: This endpoint uses a "direct RAG" approach, where the system retrieves relevant images from the Qdrant vector store and uses Gemini to generate an answer.
    *   `/graph/query`: This endpoint uses a more advanced "agentic graph" approach. The graph can decide whether to use the RAG system or a web search to answer the query, making it more flexible and powerful.

# Building and Running

**1. Backend:**

*   **Installation:**
    ```bash
    pip install -r requirements.txt
    ```
*   **Environment Variables:**
    Create a `.env` file in the `backend` directory with the following variables:
    ```
    QDRANT_API_KEY=...
    QDRANT_CLUSTER_URL=...
    GOOGLE_API_KEY=...
    VOYAGE_API_KEY=...
    TAVILY_API_KEY=...
    ```
*   **Running the server:**
    ```bash
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
    ```

**2. Frontend:**

*   Open the `index.html` file in a web browser.
*   By default, the frontend will try to connect to the backend at `http://localhost:8000`. You can change this in the settings panel of the application.

# Development Conventions

*   **Backend:** The backend code is well-structured and follows modern Python conventions. It uses type hints and Pydantic models for data validation.
*   **Frontend:** The frontend code is simple and easy to understand. It uses modern JavaScript features and a clean, modular structure.
*   **Testing:** There are no explicit tests in the project.
    *   **TODO:** Add a testing framework (e.g., `pytest`) and write tests for the backend API and RAG chain.
