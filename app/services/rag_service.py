from typing import List, Dict, Any
from langchain.chains import RetrievalQA
from langchain.vectorstores import Qdrant
from langchain.embeddings import OpenAIEmbeddings
from app.core.config import settings
from app.db.vector_db import vector_db


class RagService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)
        self.vector_store = Qdrant(
            client=vector_db.client,
            collection_name=settings.QDRANT_COLLECTION_NAME,
            embeddings=self.embeddings
        )
    
    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]] = None):
        """添加文档到向量数据库"""
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        self.vector_store.add_texts(
            texts=texts,
            metadatas=metadatas
        )
    
    def retrieve_documents(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """检索与查询相关的文档"""
        docs = self.vector_store.similarity_search(query, k=k)
        return [{
            "content": doc.page_content,
            "metadata": doc.metadata
        } for doc in docs]
    
    def generate_response(self, query: str, k: int = 5) -> str:
        """使用 RAG 生成响应"""
        # TODO: 实现 RAG 生成逻辑
        # 需要配置 LLM
        return f"Response to: {query}"


rag_service = RagService()
