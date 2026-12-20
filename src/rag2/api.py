from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from rag2.rag_hybrid import build_rag_chain

state = {}


