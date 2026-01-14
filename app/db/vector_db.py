from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from app.core.config import settings


class VectorDB:
    def __init__(self):
        self.client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            api_key=settings.QDRANT_API_KEY
        )
        self.collection_name = settings.QDRANT_COLLECTION_NAME
    
    def create_collection(self, vector_size: int = 1536, distance: Distance = Distance.COSINE):
        """创建向量数据库集合"""
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance)
        )
    
    def add_documents(self, points):
        """添加文档到向量数据库"""
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
    
    def search(self, query_vector, limit: int = 5, with_payload: bool = True):
        """向量相似性搜索"""
        return self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit,
            with_payload=with_payload
        )
    
    def delete_collection(self):
        """删除向量数据库集合"""
        self.client.delete_collection(collection_name=self.collection_name)


# 创建全局向量数据库实例
vector_db = VectorDB()
