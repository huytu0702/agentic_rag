from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uvicorn
import logging
from datetime import datetime
import time

# Import the RAG chain and graph
from rag_chain import MultimodalRAGChain
from graph import run_graph, app as graph_app

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Agentic Multimodal RAG API",
    description="API for agentic multimodal retrieval-augmented generation with smart routing and web search",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG chain and graph globally
rag_chain = None
graph_initialized = False

# Pydantic models for request/response
class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's question or query", min_length=1, max_length=1000)
    top_k: int = Field(default=3, description="Number of relevant images to retrieve", ge=1, le=10)
    
class ImageInfo(BaseModel):
    id: str
    score: float
    page_number: str
    image_base64: Optional[str] = None
    image_format: Optional[str] = None
    
class QueryResponse(BaseModel):
    answer: str
    query: str
    retrieved_images: List[ImageInfo]
    processing_time: float
    timestamp: datetime

class GraphQueryResponse(BaseModel):
    question: str
    answer: str
    retrieved_images: List[ImageInfo]
    web_search_used: bool
    context_sufficient: bool
    processing_time: float
    timestamp: datetime
    
class HealthResponse(BaseModel):
    status: str
    message: str
    timestamp: datetime
    
class ErrorResponse(BaseModel):
    error: str
    message: str
    timestamp: datetime

# Global variable to track API health
api_health = {
    "status": "initializing", 
    "message": "API is starting up",
    "startup_time": None,
    "graph_status": "not_initialized"
}

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG chain and graph on startup."""
    global rag_chain, api_health, graph_initialized
    try:
        logger.info("🚀 Starting Multimodal RAG API with Graph Support...")
        
        # Initialize RAG chain first (required by graph)
        logger.info("🔧 Initializing RAG chain...")
        rag_chain = MultimodalRAGChain()
        logger.info("✅ RAG chain initialized successfully!")
        
        # Validate graph initialization
        logger.info("🔧 Validating graph initialization...")
        test_result = run_graph("test query")
        if test_result:
            graph_initialized = True
            logger.info("✅ Graph initialized and validated successfully!")
        
        api_health = {
            "status": "healthy",
            "message": "API with Graph support is ready to serve requests",
            "startup_time": datetime.now(),
            "graph_status": "initialized" if graph_initialized else "failed"
        }
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize API components: {e}")
        api_health = {
            "status": "error",
            "message": f"Failed to initialize: {str(e)}",
            "startup_time": datetime.now(),
            "graph_status": "failed"
        }
        raise

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with API information."""
    return HealthResponse(
        status="healthy",
        message="Multimodal RAG API with Graph Support is running",
        timestamp=datetime.now()
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status=api_health["status"],
        message=f"{api_health['message']} (Graph: {api_health.get('graph_status', 'unknown')})",
        timestamp=datetime.now()
    )

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a user query and return an answer based on relevant images.
    
    - **query**: The user's question or query
    - **top_k**: Number of relevant images to retrieve (default: 3, max: 10)
    """
    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG chain is not initialized. Please try again later."
        )
    
    start_time = time.time()
    
    try:
        logger.info(f"📝 Processing query: '{request.query}'")
        
        # Process the query
        result = rag_chain.query(request.query, request.top_k)
        
        # Extract answer and retrieved images from result
        answer = result["answer"]
        retrieved_images_data = result["retrieved_images"]
        
        # Convert to ImageInfo objects
        retrieved_images = [
            ImageInfo(
                id=img["id"],
                score=img["score"],
                page_number=img["page_number"],
                image_base64=img.get("image_base64"),
                image_format=img.get("image_format")
            )
            for img in retrieved_images_data
        ]
        
        processing_time = time.time() - start_time
        
        logger.info(f"✅ Query processed successfully in {processing_time:.2f}s")
        
        return QueryResponse(
            answer=answer,
            query=request.query,
            retrieved_images=retrieved_images,
            processing_time=processing_time,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"❌ Error processing query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )

@app.post("/graph/query", response_model=GraphQueryResponse)
async def process_graph_query(request: QueryRequest):
    """
    Process a user query using the agentic RAG graph with smart routing.
    
    This endpoint uses the complete graph workflow:
    1. Retrieve documents from vectorstore
    2. Grade document relevance 
    3. Decide whether to use web search
    4. Transform query if needed
    5. Web search using Tavily (if insufficient context)
    6. Generate final answer
    
    - **query**: The user's question or query
    - **top_k**: Number of relevant images to retrieve (default: 3, max: 10)
    """
    if not graph_initialized:
        raise HTTPException(
            status_code=503,
            detail="Graph is not initialized. Please try again later."
        )
    
    start_time = time.time()
    
    try:
        logger.info(f"🔍 Processing graph query: '{request.query}'")
        
        # Process the query using the graph
        result = run_graph(request.query)
        
        # Convert retrieved images to ImageInfo objects
        retrieved_images = []
        if result.get("retrieved_images"):
            retrieved_images = [
                ImageInfo(
                    id=img["id"],
                    score=img["score"],
                    page_number=img["page_number"],
                    image_base64=img.get("image_base64"),
                    image_format=img.get("image_format")
                )
                for img in result["retrieved_images"]
            ]
        
        processing_time = time.time() - start_time
        
        logger.info(f"✅ Graph query processed successfully in {processing_time:.2f}s")
        logger.info(f"📊 Web search used: {result.get('web_search_used', False)}")
        logger.info(f"📊 Context sufficient: {result.get('context_sufficient', False)}")
        
        return GraphQueryResponse(
            question=result["question"],
            answer=result["answer"],
            retrieved_images=retrieved_images,
            web_search_used=result.get("web_search_used", False),
            context_sufficient=result.get("context_sufficient", False),
            processing_time=processing_time,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"❌ Error processing graph query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing graph query: {str(e)}"
        )

@app.post("/graph/query/async")
async def process_graph_query_async(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Process a graph query asynchronously (for long-running queries).
    Returns immediately with a task ID.
    """
    if not graph_initialized:
        raise HTTPException(
            status_code=503,
            detail="Graph is not initialized. Please try again later."
        )
    
    # Generate task ID
    task_id = f"graph_task_{int(time.time())}"
    
    # Add to background tasks
    background_tasks.add_task(process_graph_query_background, task_id, request)
    
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "Graph query is being processed in the background",
        "workflow": "agentic_rag_graph"
    }

async def process_graph_query_background(task_id: str, request: QueryRequest):
    """Background task for processing graph queries."""
    try:
        logger.info(f"🔍 Background graph task {task_id} started")
        
        # Process the query using graph
        result = run_graph(request.query)
        
        # In a real implementation, you'd store the result in a database
        logger.info(f"✅ Background graph task {task_id} completed successfully")
        logger.info(f"📊 Task {task_id} - Web search: {result.get('web_search_used', False)}")
        logger.info(f"📊 Task {task_id} - Context sufficient: {result.get('context_sufficient', False)}")
        logger.info(f"📊 Task {task_id} - Images retrieved: {len(result.get('retrieved_images', []))}")
        
    except Exception as e:
        logger.error(f"❌ Background graph task {task_id} failed: {e}")

@app.post("/query/async")
async def process_query_async(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Process a query asynchronously (for long-running queries).
    Returns immediately with a task ID.
    """
    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG chain is not initialized. Please try again later."
        )
    
    # For now, we'll process synchronously but return a task ID
    # In a real implementation, you'd use Celery or similar for background tasks
    task_id = f"task_{int(time.time())}"
    
    # Add to background tasks (simplified implementation)
    background_tasks.add_task(process_query_background, task_id, request)
    
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "Query is being processed in the background"
    }

async def process_query_background(task_id: str, request: QueryRequest):
    """Background task for processing queries."""
    try:
        # Process the query
        result = rag_chain.query(request.query, request.top_k)
        
        # In a real implementation, you'd store the result in a database
        # and allow the client to poll for the result
        logger.info(f"✅ Background task {task_id} completed successfully")
        logger.info(f"📊 Task {task_id} result: {result['success']} - {len(result['retrieved_images'])} images retrieved")
        
    except Exception as e:
        logger.error(f"❌ Background task {task_id} failed: {e}")

@app.get("/info")
async def get_api_info():
    """Get API information and capabilities."""
    return {
        "name": "Agentic Multimodal RAG API",
        "version": "2.0.0",
        "description": "API for agentic multimodal retrieval-augmented generation with smart routing",
        "capabilities": [
            "Text-to-image retrieval",
            "Image analysis with Gemini",
            "Multimodal question answering",
            "Agentic workflow with smart routing",
            "Document relevance grading",
            "Web search integration (Tavily)",
            "Query transformation",
            "Hybrid RAG + Web search"
        ],
        "models": {
            "embedding": "voyage-multimodal-3",
            "vision": "gemini-2.5-flash",
            "vector_store": "Qdrant",
            "web_search": "Tavily API"
        },
        "graph_workflow": [
            "1. Retrieve documents from vectorstore",
            "2. Grade document relevance",
            "3. Decide: sufficient context or web search needed",
            "4. Transform query (if web search needed)",
            "5. Web search using Tavily",
            "6. Generate final answer"
        ],
        "endpoints": [
            "POST /query - Process a query (direct RAG)",
            "POST /graph/query - Process a query using agentic graph",
            "POST /query/async - Process a query asynchronously (direct RAG)",
            "POST /graph/query/async - Process a graph query asynchronously",
            "GET /health - Health check",
            "GET /info - API information"
        ],
        "graph_status": api_health.get("graph_status", "unknown")
    }

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return {
        "error": "Internal server error",
        "message": "An unexpected error occurred",
        "timestamp": datetime.now()
    }

if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
