import os
import base64
import io
from typing import List, Dict, Any
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image
import numpy as np
from voyageai import Client

# Load environment variables
load_dotenv()


class MultimodalRAGChain:
    def __init__(self):
        """Initialize the multimodal RAG chain with necessary clients and models."""
        # Environment variables
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")
        self.qdrant_cluster_url = os.getenv("QDRANT_CLUSTER_URL")
        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        self.voyage_api_key = os.getenv("VOYAGE_API_KEY")

        # Initialize clients
        self.qdrant_client = QdrantClient(
            url=self.qdrant_cluster_url,
            api_key=self.qdrant_api_key,
        )

        # Initialize Gemini for image analysis
        self.gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-pro", google_api_key=self.google_api_key, temperature=0.1
        )

        # Initialize Voyage AI for query embedding
        self.voyage_client = Client(api_key=self.voyage_api_key)
        self.voyage_model = "voyage-multimodal-3"

        # Collection name
        self.collection_name = "multimodal-rag"

        print("🔗 Multimodal RAG Chain initialized successfully!")

    def query_to_embedding(self, query: str) -> np.ndarray:
        """Convert text query to embedding using Voyage AI."""
        try:
            query_vector = np.array(
                self.voyage_client.multimodal_embed(
                    inputs=[[query]], model="voyage-multimodal-3", input_type="query"
                ).embeddings[0]
            )
            return query_vector
        except Exception as e:
            print(f"Error generating query embedding: {e}")
            raise

    def retrieve_relevant_images(
        self, query: str, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant images from Qdrant based on query similarity."""
        try:
            # Convert query to embedding
            query_embedding = self.query_to_embedding(query)

            # Search in Qdrant
            search_results = self.qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding.tolist(),
                limit=top_k,
                with_payload=True,
            )

            # Process results
            retrieved_images = []
            for result in search_results:
                image_data = {
                    "id": str(result.id),
                    "score": result.score,
                    "page_number": str(result.payload.get("page_number", "Unknown")),
                    "image_base64": result.payload.get("image", ""),
                    "image_format": result.payload.get("image_format", "base64_png"),
                }
                retrieved_images.append(image_data)

            print(
                f"📸 Retrieved {len(retrieved_images)} relevant images for query: '{query}'"
            )
            return retrieved_images

        except Exception as e:
            print(f"Error retrieving images: {e}")
            return []

    def base64_to_image(self, base64_string: str) -> Image.Image:
        """Convert base64 string back to PIL Image."""
        try:
            image_data = base64.b64decode(base64_string)
            image = Image.open(io.BytesIO(image_data))
            return image
        except Exception as e:
            print(f"Error converting base64 to image: {e}")
            raise

    def analyze_images_with_gemini(
        self, query: str, images: List[Dict[str, Any]], extra_context: str | None = None
    ) -> str:
        """Use Gemini to analyze the retrieved images and answer the query."""
        try:
            if not images:
                return "I couldn't find any relevant images to analyze for your query."

            # Prepare the system message with improved instructions
            system_message = SystemMessage(
                content="""
            You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
            
            IMPORTANT GUIDELINES:
            1. If the information is not explicitly mentioned in the images, clearly state that
            2. If you find partial information, mention what you found and what's missing
            3. If the question asks for specific data (revenue, dates, numbers) that's not in the images, acknowledge this
            4. Be honest about limitations - don't make up information
            5. If you can't answer the question from the images, suggest that web search might help
            6. Keep responses concise (2-3 sentences maximum)
            7. Focus on what information IS available in the images
            """
            )

            # Prepare the user message with images
            image_parts = []
            for i, img_data in enumerate(images):
                try:
                    image = self.base64_to_image(img_data["image_base64"])
                    image_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{img_data['image_base64']}"
                            },
                        }
                    )
                except Exception as e:
                    print(f"Error processing image {i}: {e}")
                    continue

            # Add text content with improved prompt
            text_content = f"""
            User Query: {query}
            
            I've found {len(images)} relevant images to analyze. Please examine these images and provide a detailed answer to the user's question.
            
            For each image, consider:
            - Page number: {[img.get('page_number', 'Unknown') for img in images]}
            - Relevance score: {[f"{img.get('score', 0):.3f}" for img in images]}
            
            INSTRUCTIONS:
            - If the specific information requested is not in these images, clearly state this
            - If you find related information, mention what you found
            - If the question asks for current/future data (like 2025 revenue) that's not in historical documents, acknowledge this limitation
            - Be helpful and suggest alternatives when information is not available
            """

            if extra_context:
                extra_context = extra_context.strip()
                if extra_context:
                    text_content += f"\n\nAdditional textual context (from web search or prior retrieval):\n{extra_context}\n"

            image_parts.append({"type": "text", "text": text_content})

            # Create the user message
            user_message = HumanMessage(content=image_parts)

            # Get response from Gemini
            response = self.gemini_llm.invoke([system_message, user_message])

            return response.content

        except Exception as e:
            print(f"Error analyzing images with Gemini: {e}")
            return f"Sorry, I encountered an error while analyzing the images: {str(e)}"

    def query(self, user_question: str, top_k: int = 3) -> Dict[str, Any]:
        """Main method to process a user query and return an answer with metadata."""
        try:
            print(f"🤔 Processing query: '{user_question}'")

            # Step 1: Retrieve relevant images
            relevant_images = self.retrieve_relevant_images(user_question, top_k)

            if not relevant_images:
                return {
                    "answer": "I couldn't find any relevant images for your query. Please try rephrasing your question or ask about different content.",
                    "retrieved_images": [],
                    "success": False,
                }

            # Step 2: Analyze images with Gemini
            answer = self.analyze_images_with_gemini(user_question, relevant_images)

            # Prepare retrieved images info for API response
            retrieved_images_info = []
            for img in relevant_images:
                retrieved_images_info.append(
                    {
                        "id": img["id"],
                        "score": img["score"],
                        "page_number": img["page_number"],
                        "image_base64": img.get("image_base64", ""),
                        "image_format": img.get("image_format", "base64_png"),
                    }
                )

            return {
                "answer": answer,
                "retrieved_images": retrieved_images_info,
                "success": True,
            }

        except Exception as e:
            print(f"Error in query processing: {e}")
            return {
                "answer": f"Sorry, I encountered an error while processing your query: {str(e)}",
                "retrieved_images": [],
                "success": False,
            }


def main():
    """Main function to demonstrate the multimodal RAG chain."""
    # Initialize the RAG chain
    rag_chain = MultimodalRAGChain()

    # Example usage
    print("\n" + "=" * 50)
    print("🔍 Multimodal RAG Chain Demo")
    print("=" * 50)

    # Test queries
    test_queries = ["Total automotive revenues of q1 2025"]

    for i, query in enumerate(test_queries, 1):
        print(f"\n📝 Query {i}: {query}")
        print("-" * 40)

        try:
            answer = rag_chain.query(query)
            print(f"💬 Answer: {answer}")
        except Exception as e:
            print(f"❌ Error: {e}")

        print("-" * 40)


if __name__ == "__main__":
    main()
