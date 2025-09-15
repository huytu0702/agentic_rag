import qdrant_client
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
import os
import base64
import io

import os
import fitz  # PyMuPDF
from PIL import Image

def image_to_base64(image: Image.Image) -> str:
    """
    Convert PIL Image to base64 string
    
    Args:
        image (Image.Image): PIL Image object
        
    Returns:
        str: Base64 encoded string of the image
    """
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return img_str


def pdf_file_to_screenshots(file_path: str, zoom: float = 1.0) -> list[Image.Image]:
    """
    Chuyển đổi các trang của một file PDF cục bộ thành danh sách các đối tượng hình ảnh PIL.

    Args:
        file_path (str): Đường dẫn đến file PDF trên máy tính.
        zoom (float): Hệ số phóng to. Mặc định là 1.0 (không phóng to).

    Returns:
        list[Image.Image]: Một danh sách các đối tượng hình ảnh PIL, mỗi ảnh là một trang của file PDF.
        
    Raises:
        FileNotFoundError: Nếu không tìm thấy file tại đường dẫn đã cho.
        ValueError: Nếu file không phải là file PDF.
    """
    # Đảm bảo đường dẫn file tồn tại
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file tại đường dẫn: '{file_path}'")
        
    # Đảm bảo file có phần mở rộng là .pdf
    if not file_path.lower().endswith(".pdf"):
        raise ValueError("File được chỉ định không phải là file PDF.")

    images = []
    
    # Mở file PDF trực tiếp từ đường dẫn bằng câu lệnh 'with' để đảm bảo file được đóng đúng cách
    with fitz.open(file_path) as pdf:
        # Tạo ma trận biến đổi để phóng to/thu nhỏ
        mat = fitz.Matrix(zoom, zoom)
        
        # Lặp qua từng trang, render thành pixmap và chuyển đổi sang ảnh PIL
        for page in pdf:
            pix = page.get_pixmap(matrix=mat)

            # Chuyển đổi pixmap sang ảnh PIL
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)

    return images

document = pdf_file_to_screenshots("TSLA-Q1-2025-Update.pdf")

from voyageai import Client

voyage_api_key = os.getenv("VOYAGE_API_KEY")

vo = Client(api_key=voyage_api_key)

MODEL_NAME = "voyage-multimodal-3"

import numpy as np

document_vectors = np.array(
    vo.multimodal_embed(
        inputs=[[page] for page in document],
        model=MODEL_NAME,
        input_type="document"
    ).embeddings
)

from qdrant_client import QdrantClient, models

load_dotenv()
qdrant_api_key = os.getenv("QDRANT_API_KEY")
qdrant_cluster_url = os.getenv("QDRANT_CLUSTER_URL")

client = QdrantClient(
    url=qdrant_cluster_url,
    api_key=qdrant_api_key,
)

collection_name = "multimodal-rag"

client.recreate_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=1024,
        distance=models.Distance.COSINE,
    ),
)

for i, embedding in enumerate(document_vectors):
    # Convert PIL image to base64 string for storage
    image_base64 = image_to_base64(document[i])
    point = models.PointStruct(
        id=i, 
        vector=embedding, 
        payload={
            'image': image_base64,
            'page_number': i + 1,
            'image_format': 'base64_png'
        }
    )
    client.upsert(collection_name=collection_name, points=[point])

print(f"Successfully stored {len(document_vectors)} pages in Qdrant collection '{collection_name}'")