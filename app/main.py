from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.health import router as health_router
from app.api.routes.rag import router as rag_router
from app.api.routes.system import router as system_router
from app.api.routes.evaluation import router as evaluation_router
from app.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="RAG service for German and EU legal information"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
        "http://192.168.0.5:5173",
        "http://172.21.0.1:5173",
        "http://10.41.0.8:5173",
        "http://0.0.0.0:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UI_FILE = Path(__file__).resolve().parents[1] / "frontend" / "index.html"


@app.get("/")
def root():
    return {
        "message": "Legal RAG API is running",
        "env": settings.APP_ENV
    }


@app.get("/ui")
def ui() -> FileResponse:
    return FileResponse(UI_FILE)


app.include_router(health_router, prefix=settings.API_PREFIX)
app.include_router(rag_router, prefix=settings.API_PREFIX)
app.include_router(system_router, prefix=settings.API_PREFIX)
app.include_router(evaluation_router)