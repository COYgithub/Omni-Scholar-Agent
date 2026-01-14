from fastapi import APIRouter, Depends
from pydantic import BaseModel

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = None


class ChatResponse(BaseModel):
    message: str


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """聊天接口"""
    # TODO: 实现聊天逻辑
    return ChatResponse(message="Hello from chat API!")


@router.post("/stream", response_model=ChatResponse)
async def chat_stream(request: ChatRequest):
    """流式聊天接口"""
    # TODO: 实现流式聊天逻辑
    return ChatResponse(message="Hello from streaming chat API!")
