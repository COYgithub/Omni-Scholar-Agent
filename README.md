# Omni-Scholar Agent

Python AI 项目 with FastAPI

## 项目结构

```
/app
├── /api         # 接口层
├── /core        # 核心逻辑
├── /services    # RAG/Agent服务
└── /db          # 向量库连接
```

## 依赖

- FastAPI
- LangChain
- LangGraph
- Qdrant Client
- VLLM Python Client

## 安装和运行

```bash
poetry install
poetry run uvicorn app.main:app --reload
```
