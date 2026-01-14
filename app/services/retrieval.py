"""
混合检索器实现，集成向量检索和关键词检索
"""
import asyncio
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi
from app.db.vector_db import vector_db
from qdrant_client.http import models
from transformers import AutoTokenizer, AutoModel
import torch


@dataclass
class SearchResult:
    """搜索结果数据类"""
    id: str
    content: str
    score: float
    metadata: Dict[str, Any]


class BM25Retriever:
    """BM25 关键词检索器"""
    
    def __init__(self, documents: List[str]):
        self.documents = documents
        self.tokenized_docs = [doc.split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
    
    async def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """异步关键词检索"""
        loop = asyncio.get_event_loop()
        # 在线程池中运行同步 BM25 搜索
        scores = await loop.run_in_executor(None, lambda: self.bm25.get_scores(query.split()))
        
        # 获取 top_k 结果
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只保留有分数的结果
                results.append(SearchResult(
                    id=f"bm25_{idx}",
                    content=self.documents[idx],
                    score=float(scores[idx]),
                    metadata={"source": "bm25"}
                ))
        
        return results


class VectorRetriever:
    """向量检索器"""
    
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.client = vector_db.client
    
    async def search(self, query_vector: List[float], top_k: int = 10) -> List[SearchResult]:
        """异步向量检索"""
        loop = asyncio.get_event_loop()
        
        def sync_search():
            return self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True
            )
        
        search_results = await loop.run_in_executor(None, sync_search)
        
        results = []
        for point in search_results:
            payload = point.payload if point.payload else {}
            results.append(SearchResult(
                id=str(point.id),
                content=payload.get("content", ""),
                score=point.score,
                metadata=payload.get("metadata", {})
            ))
        
        return results


def reciprocal_rank_fusion(results_list: List[List[SearchResult]], 
                          weights: List[float] = None, 
                          k: float = 60.0) -> List[SearchResult]:
    """
    Reciprocal Rank Fusion (RRF) 函数，用于合并多个检索结果
    """
    if weights is None:
        weights = [1.0] * len(results_list)
    
    # 创建结果字典，key 是文档ID，value 是加权得分
    fused_scores = {}
    
    for results, weight in zip(results_list, weights):
        for rank, result in enumerate(results):
            doc_id = result.id
            rrf_score = weight / (k + rank + 1)
            
            if doc_id in fused_scores:
                fused_scores[doc_id]["score"] += rrf_score
                fused_scores[doc_id]["result"].score += rrf_score  # 更新原始结果的分数
            else:
                # 复制结果并更新分数
                updated_result = SearchResult(
                    id=result.id,
                    content=result.content,
                    score=rrf_score,
                    metadata=result.metadata
                )
                fused_scores[doc_id] = {
                    "score": rrf_score,
                    "result": updated_result
                }
    
    # 按照融合后的分数排序
    sorted_results = sorted(
        fused_scores.values(), 
        key=lambda x: x["score"], 
        reverse=True
    )
    
    # 返回排序后的结果
    return [item["result"] for item in sorted_results]


class BGEPipeline:
    """BGE 重排序模型"""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
    
    async def rerank(self, query: str, documents: List[str], top_k: int = 20) -> List[Tuple[str, float]]:
        """异步重排序"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            lambda: self._sync_rerank(query, documents, top_k)
        )
    
    def _sync_rerank(self, query: str, documents: List[str], top_k: int = 20) -> List[Tuple[str, float]]:
        """同步执行重排序"""
        pairs = [[query, doc] for doc in documents]
        
        with torch.no_grad():
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
            )
            scores = self.model(**inputs, return_dict=True).logits.view(-1).float()
        
        # 获取 top_k 结果
        top_indices = torch.topk(scores, min(top_k, len(documents))).indices.tolist()
        top_scores = torch.topk(scores, min(top_k, len(documents))).values.tolist()
        
        results = [(documents[i], float(score)) for i, score in zip(top_indices, top_scores)]
        return results


class HybridRetriever:
    """混合检索器，结合向量检索、BM25 检索和 BGE 重排序"""
    
    def __init__(self, collection_name: str, bm25_docs: List[str] = None):
        self.vector_retriever = VectorRetriever(collection_name)
        self.bm25_retriever = None
        
        if bm25_docs:
            self.bm25_retriever = BM25Retriever(bm25_docs)
        
        self.reranker = BGEPipeline()
    
    async def search(self, 
                    query: str, 
                    query_embedding: List[float] = None, 
                    top_k: int = 20, 
                    vector_weight: float = 0.7, 
                    bm25_weight: float = 0.3) -> List[SearchResult]:
        """
        混合检索主函数
        
        Args:
            query: 查询文本
            query_embedding: 查询向量（如果不提供，需要通过外部方式获取）
            top_k: 返回结果数量
            vector_weight: 向量检索权重
            bm25_weight: BM25 检索权重
        """
        # 并行执行向量检索和 BM25 检索
        vector_results = []
        bm25_results = []
        
        # 如果提供了查询向量，则执行向量检索
        if query_embedding is not None:
            vector_results = await self.vector_retriever.search(query_embedding, top_k=top_k)
        
        # 如果初始化了 BM25 检索器，则执行 BM25 检索
        if self.bm25_retriever is not None:
            bm25_results = await self.bm25_retriever.search(query, top_k=top_k)
        
        # 使用 RRF 合并结果
        all_results = []
        weights = []
        
        if vector_results:
            all_results.append(vector_results)
            weights.append(vector_weight)
        
        if bm25_results:
            all_results.append(bm25_results)
            weights.append(bm25_weight)
        
        if not all_results:
            return []
        
        fused_results = reciprocal_rank_fusion(all_results, weights=weights)
        
        # 获取前20个结果进行重排序
        top_20_results = fused_results[:min(20, len(fused_results))]
        
        # 提取文档内容用于重排序
        documents_to_rerank = [result.content for result in top_20_results]
        
        # 执行 BGE 重排序
        reranked_pairs = await self.reranker.rerank(query, documents_to_rerank, top_k=len(documents_to_rerank))
        
        # 重新构建结果，使用重排序后的顺序和分数
        final_results = []
        for doc_content, rerank_score in reranked_pairs:
            # 找到对应的原始结果并更新分数
            original_result = next((r for r in top_20_results if r.content == doc_content), None)
            if original_result:
                final_result = SearchResult(
                    id=original_result.id,
                    content=original_result.content,
                    score=rerank_score,
                    metadata={**original_result.metadata, "reranked_score": rerank_score}
                )
                final_results.append(final_result)
        
        return final_results[:top_k]