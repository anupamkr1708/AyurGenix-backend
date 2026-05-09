from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from auth.security import get_current_user
from chat import service as chat_service

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post("/stream")
def chat_stream(
    payload: dict,
    user=Depends(
        get_current_user
    ),
):
    if chat_service.rag_system is None:

        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized",
        )

    query = payload.get(
        "query",
        "",
    ).strip()

    if not query:

        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty",
        )

    generator = chat_service.rag_system.generate_stream(
        query
    )

    return StreamingResponse(
        generator,
        media_type="text/plain",
    )
