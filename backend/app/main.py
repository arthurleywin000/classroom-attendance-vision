from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.session import reset_engine
from app.routers import attendance, cameras, classrooms, health, reviews, sessions, students
from app.settings import settings


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        yield
    finally:
        reset_engine()


app = FastAPI(
    title="Classroom Attendance API",
    version="0.1.0",
    description="Starter API for quality-aware, session-based classroom attendance.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(students.router, prefix="/api")
app.include_router(classrooms.router, prefix="/api")
app.include_router(cameras.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")
app.include_router(attendance.router, prefix="/api")
app.include_router(reviews.router, prefix="/api")


@app.get("/")
def root():
    return {"name": "Classroom Attendance API", "docs": "/docs", "status": "starter"}
