### Generate

from langchain_core.output_parsers import StrOutputParser
from config import llm_generate

# Prompt
rag_prompt = """You are an expert financial analyst for question-answering tasks. 

Use the following pieces of retrieved context to answer the question. 

If you don't know the answer, just say that you don't know. 

Use three sentences maximum and keep the answer concise.

Question: {question} 

Context: {context} 

Answer:"""

# LLM
llm = llm_generate
