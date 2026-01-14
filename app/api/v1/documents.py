from fastapi import APIRouter, UploadFile, File, Depends
from pydantic import BaseModel
from typing import List, Optional

router = APIRouter()


class DocumentResponse(BaseModel):
    id: str
    title: str
    content: str
    metadata: Optional[dict] = None


@router.post("/upload", response_model=List[DocumentResponse])
async def upload_documents(files: List[UploadFile] = File(...)):
    """上传文档"""
    # TODO: 实现文档上传逻辑
    return []


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str):
    """获取单个文档"""
    # TODO: 实现获取文档逻辑
    return DocumentResponse(id=document_id, title="Test Document", content="Test content")


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    """删除文档"""
    # TODO: 实现删除文档逻辑
    return {"message": f"Document {document_id} deleted successfully"}


@router.get("/", response_model=List[DocumentResponse])
async def list_documents(skip: int = 0, limit: int = 10):
    """列出所有文档"""
    # TODO: 实现列出文档逻辑
    return []
