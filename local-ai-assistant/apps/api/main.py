from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.routes.system import router as system_router
from apps.api.routes.actions import router as actions_router
from apps.api.routes.recommendations import router as rec_router
from apps.api.routes.anomalies import router as anomalies_router
from apps.api.routes.chat import router as chat_router
from apps.db.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Local AI Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://192.168.1.100:5173",  # cambia esta IP por la tuya si quieres acceder desde esa IP
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(system_router, prefix="/system", tags=["system"])
app.include_router(actions_router, prefix="/actions", tags=["actions"])
app.include_router(rec_router, prefix="/recommendations", tags=["recommendations"])
app.include_router(anomalies_router, prefix="/anomalies", tags=["anomalies"])
app.include_router(chat_router, prefix="/chat", tags=["chat"])