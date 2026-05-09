from fastapi import HTTPException

from db import crud
from agentic_rag_core import RobustAyurvedicRAG

rag_system: RobustAyurvedicRAG | None = None


def init_rag(
    rag: RobustAyurvedicRAG,
):
    global rag_system
    rag_system = rag


def run_chat(
    db,
    user,
    query: str,
    conversation_id: str | None,
):

    if rag_system is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized",
        )

    query = query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Empty query",
        )

    # ------------------------------------------------------------------
    # Create / validate conversation
    # ------------------------------------------------------------------

    if not conversation_id:

        conv = crud.create_conversation(
            db,
            user.id,
            title=query[:50],
        )

        conversation_id = str(conv.id)

    else:

        conv = crud.get_conversation(
            db,
            conversation_id,
            user.id,
        )

        if not conv:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
            )

    # ------------------------------------------------------------------
    # Store user message
    # ------------------------------------------------------------------

    crud.create_message(
        db=db,
        conversation_id=conversation_id,
        role="user",
        content=query,
    )

    # ------------------------------------------------------------------
    # Load DB history
    # ------------------------------------------------------------------

    history = crud.get_conversation_messages(
        db,
        conversation_id,
    )

    formatted_history = [
        {
            "role": m.role,
            "content": m.content,
        }
        for m in history[:-1][-8:]
    ]

    # ------------------------------------------------------------------
    # Reset + replay memory
    # ------------------------------------------------------------------

    rag_system.reset_conversation(
        conversation_id
    )

    for msg in formatted_history:

        rag_system.chat(
            msg["content"],
            session_id=conversation_id,
            use_memory=True,
            verbose=False
        )

    # ------------------------------------------------------------------
    # Ask RAG
    # ------------------------------------------------------------------

    result = rag_system.chat(
        query,
        session_id=conversation_id,
        use_memory=True,
        verbose=False
    )

    answer = result.get(
        "answer",
        "No answer generated.",
    )

    confidence = float(
        result.get(
            "confidence",
            0.0,
        )
    )

    # ------------------------------------------------------------------
    # Safety gate
    # ------------------------------------------------------------------

    if confidence < 0.45:

        answer = (
            "I'm not fully confident about this answer "
            "based on the available Ayurvedic texts. "
            "Could you please rephrase your question "
            "or provide more detail?"
        )

        result["sources"] = []

    # ------------------------------------------------------------------
    # Store assistant message
    # ------------------------------------------------------------------

    crud.create_message(
        db=db,
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
        confidence=str(confidence),
    )

    # ------------------------------------------------------------------
    # Token accounting
    # ------------------------------------------------------------------

    tokens_used = 0

    if "usage" in result:

        usage = result["usage"]

        tokens_used = int(
            usage.get(
                "total_tokens",
                0,
            )
        )

    elif (
        "prompt_tokens" in result
        or
        "completion_tokens" in result
    ):

        tokens_used = (
            int(
                result.get(
                    "prompt_tokens",
                    0,
                )
            )
            +
            int(
                result.get(
                    "completion_tokens",
                    0,
                )
            )
        )

    else:

        tokens_used = max(
            1,
            len(query + answer) // 4,
        )

    crud.increment_usage(
        db=db,
        user_id=user.id,
        tokens=tokens_used
    )

    # ------------------------------------------------------------------
    # Response
    # ------------------------------------------------------------------

    return {
        "conversation_id": conversation_id,
        "answer": answer,
        "confidence": confidence,
        "sources": result.get(
            "sources",
            [],
        ),
    }
