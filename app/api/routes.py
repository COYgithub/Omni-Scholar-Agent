from fastapi import APIRouter
from app.api.v1 import chat, documents

api_router = APIRouter()

# 包含 v1 版本的路由
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])
api_router.include_router(documents.router, prefix="/documents", tags=["documents"])
