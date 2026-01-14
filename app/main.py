from fastapi import FastAPI
from app.api.routes import api_router
from app.core.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Python AI 项目 with FastAPI",
    version=settings.PROJECT_VERSION
)

# 包含 API 路由
app.include_router(api_router, prefix=settings.API_V1_STR)

@app.get("/")
async def root():
    return {"message": "Welcome to Omni-Scholar Agent!"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
