from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field


# ----------------------------------------
# Conversation Schemas
# ----------------------------------------

class ConversationCreate(BaseModel):
    title: Optional[str] = None


class ConversationOut(BaseModel):
    id: UUID
    title: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True
        json_encoders = {
            UUID: lambda v: str(v)
        }


# ----------------------------------------
# Message Schemas
# ----------------------------------------

class MessageCreate(BaseModel):
    conversation_id: UUID
    content: str


class MessageOut(BaseModel):
    id: UUID
    role: str
    content: str
    created_at: datetime

    class Config:
        from_attributes = True
        json_encoders = {
            UUID: lambda v: str(v)
        }


# ----------------------------------------
# Chat Schemas
# ----------------------------------------

class ChatRequest(BaseModel):
    conversation_id: Optional[UUID] = None
    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User query",
    )


class ChatResponse(BaseModel):
    conversation_id: UUID
    answer: str
    confidence: float
    sources: list
