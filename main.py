"""
FastAPI application entrypoint.

Run with:  uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes import meta, predictions
from services.model_loader import model_store

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all six models exactly once, at startup.
    logger.info("Starting up: loading ML models...")
    model_store.load_all()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Patient Outcome Prediction API",
    description="Serves predictions from six trained clinical outcome models.",
    version="1.0.0",
    lifespan=lifespan,
)

# In production set FRONTEND_URL to your GitHub Pages URL.
# Falls back to wildcard for local development.
_frontend_url = os.getenv("FRONTEND_URL", "*")
_origins = ["*"] if _frontend_url == "*" else [_frontend_url.rstrip("/")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predictions.router)
app.include_router(meta.router)


@app.get("/")
def root() -> dict:
    return {"message": "Patient Outcome Prediction API is running. See /docs."}
