# Multimodal RAG Chatbot with Agentic Backend

This project is a web-based, multimodal, retrieval-augmented generation (RAG) chatbot. It uses a sophisticated agentic backend to answer user queries by retrieving relevant information from a document and dynamically deciding whether to augment its knowledge with a web search.

The frontend is a clean, simple chat interface that displays the generated answers, retrieved images, and metadata about the decision-making process of the backend agent.

## Features

*   **Intuitive Chat Interface**: A simple and clean web-based UI for interacting with the chatbot.
*   **Multimodal RAG Pipeline**: Answers questions by analyzing text and images retrieved from a vector database.
*   **Agentic Graph Backend (Adaptive RAG)**: Utilizes LangGraph to create a smart agent that can:
    *   Retrieve relevant documents/images from a Qdrant vector store.
    *   Grade the relevance of the retrieved context.
    *   Dynamically decide whether to perform a web search using the Tavily API if the context is insufficient.
    *   Generate a final answer based on the combined context.
*   **Dual Query Modes**:
    1.  **Direct RAG**: A straightforward RAG pipeline for quick answers based only on the document.
    2.  **Agentic Graph**: A more advanced workflow for complex questions that may require external information.
*   **RESTful API**: A FastAPI backend that exposes clear endpoints for querying the system.

## Demo

![demo](./demo/demo.png)

## Architecture

The application is composed of a separate frontend and backend.

![Agentic Graph](./graph.png)

### Frontend

*   A single-page application built with **HTML, CSS, and vanilla JavaScript**.
*   Communicates with the backend via REST API calls.
*   Features a toggle to switch between the "Direct RAG" and "Agentic Graph" modes.
*   Renders retrieved images and metadata from the agent, providing transparency into its process (e.g., whether a web search was performed).

### Backend

*   A **Python** application built with the **FastAPI** framework.
*   **`rag_chain.py`**: Implements the core multimodal RAG logic. It uses Voyage AI to create query embeddings, Qdrant to retrieve images, and Google's Gemini model to generate answers from the visual context.
*   **`graph.py`**: Implements the agentic workflow using **LangGraph**. This graph defines a state machine that routes user queries through a series of nodes: retrieving from the vector store, grading document relevance, performing a web search, and generating a final answer.
*   **`api.py`**: Defines the FastAPI application and its endpoints. It serves two primary endpoints:
    *   `/query`: For the Direct RAG chain.
    *   `/graph/query`: For the agentic graph workflow.

## Technology Stack

**Backend:**
*   **Framework**: FastAPI
*   **Core Libraries**:
    *   `langchain`
    *   `langgraph`
    *   `qdrant-client`
    *   `voyageai`
    *   `langchain-google-genai`
    *   `tavily-python`
*   **Server**: Uvicorn

**Frontend:**
*   HTML, CSS, JavaScript

## Setup and Installation

### 1. Backend

*   **Prerequisites**: Python 3.10+

*   **Clone & Install Dependencies**:
    ```bash
    git clone <repository-url>
    cd <repository-folder>
    pip install -r requirements.txt
    ```

*   **Environment Variables**:
    Create a `.env` file in the `backend` directory (you can copy `backend/env_template.txt`).
    ```dotenv
    QDRANT_API_KEY="..."
    QDRANT_CLUSTER_URL="..."
    GOOGLE_API_KEY="..."
    VOYAGE_API_KEY="..."
    TAVILY_API_KEY="..."
    ```

*   **Create Vector Store**:
    Populate your Qdrant vector database with the source document.
    ```bash
    # Make sure your .env file is configured
    cd backend
    python create_vectorstore.py
    ```

*   **Run Server**:
    ```bash
    # From the project root directory
    uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
    ```

### 2. Frontend

*   Open the `frontend/index.html` file in a modern web browser.
*   The frontend connects to `http://localhost:8000` by default. This can be changed in the settings panel in the UI.

## API Endpoints

*   `POST /query`: Processes a query using the **Direct RAG** chain.
*   `POST /graph/query`: Processes a query using the **Agentic Graph**.
*   `GET /health`: Health check endpoint.
*   `GET /info`: Provides API capabilities and configuration details.

## Key Files

```
.
├── backend/
│   ├── api.py              # FastAPI application, endpoints
│   ├── graph.py            # LangGraph agentic workflow
│   ├── rag_chain.py        # Core multimodal RAG logic
│   ├── create_vectorstore.py # Script to populate vector DB
│   └── ...
├── frontend/
│   ├── index.html          # Main application HTML
│   ├── app.js              # Frontend JavaScript logic
│   └── styles.css          # UI Styles
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Future Improvements

-   [ ] **Add a Testing Framework**: Implement a `pytest` suite for the backend.
-   [ ] **Async Task Management**: Replace `BackgroundTasks` with a robust system like Celery.
-   [ ] **Streaming Responses**: Stream generated answers to the frontend for better UX.

## References

*   [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)
*   [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
*   [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Generation with Question Complexity](https://arxiv.org/abs/2403.14403)