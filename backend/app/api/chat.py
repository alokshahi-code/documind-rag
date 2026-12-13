"""RAG query, streaming, and conversation endpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import StreamingResponse

from app.api.deps import get_chat_history, get_rag_service
from app.schemas.chat import (
    ChatMessageResponse,
    ChatResponse,
    ChatSessionCreate,
    ChatSessionDetail,
    ChatSessionResponse,
    ChatSessionUpdate,
    ClearConversationResponse,
    QueryRequest,
)
from app.services.chat_history_service import ChatHistoryService
from app.services.rag_service import PreparedRAG, RAGService
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["chat"])


def _sse(event: dict[str, object]) -> str:
    name = str(event.get("event", "message"))
    data = json.dumps(event.get("data", {}), ensure_ascii=False)
    return f"event: {name}\ndata: {data}\n\n"


def _stream_events(rag: RAGService, prepared: PreparedRAG) -> Iterator[str]:
    try:
        for event in rag.stream_prepared(prepared):
            yield _sse(event)
    except Exception:
        logger.exception("Unexpected SSE stream failure")
        yield _sse(
            {
                "event": "error",
                "data": {"message": "The response stream was interrupted. Please try again."},
            }
        )


@router.post(
    "/chat/query",
    response_model=ChatResponse,
    summary="Ask a question about uploaded documents",
)
def query_documents(
    request: QueryRequest, rag: RAGService = Depends(get_rag_service)
) -> ChatResponse:
    """Run semantic retrieval and grounded generation, returning citations."""
    return rag.answer(request)


@router.post(
    "/chat/stream",
    summary="Ask a question with a streaming SSE response",
    response_class=StreamingResponse,
)
def stream_query(
    request: QueryRequest, rag: RAGService = Depends(get_rag_service)
) -> StreamingResponse:
    """Stream retrieval metadata followed by answer tokens over Server-Sent Events."""
    # Prepare before returning so configuration/validation errors keep proper HTTP status.
    prepared = rag.prepare(request)
    return StreamingResponse(
        _stream_events(rag, prepared),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post(
    "/chat/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a conversation",
)
def create_session(
    payload: ChatSessionCreate | None = None,
    history: ChatHistoryService = Depends(get_chat_history),
) -> ChatSessionResponse:
    return history.create_session(payload.title if payload else "New conversation")


@router.get(
    "/chat/sessions",
    response_model=list[ChatSessionResponse],
    summary="List conversations",
)
def list_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    history: ChatHistoryService = Depends(get_chat_history),
) -> list[ChatSessionResponse]:
    return history.list_sessions(limit=limit)


@router.get(
    "/chat/sessions/{session_id}",
    response_model=ChatSessionDetail,
    summary="Get a conversation with messages",
)
def get_session(
    session_id: str, history: ChatHistoryService = Depends(get_chat_history)
) -> ChatSessionDetail:
    return history.get_session_detail(session_id)


@router.patch(
    "/chat/sessions/{session_id}",
    response_model=ChatSessionResponse,
    summary="Rename a conversation",
)
def rename_session(
    session_id: str,
    payload: ChatSessionUpdate,
    history: ChatHistoryService = Depends(get_chat_history),
) -> ChatSessionResponse:
    """Change a conversation's display title without touching its messages."""
    return history.rename_session(session_id, payload.title)


@router.get(
    "/chat/sessions/{session_id}/messages",
    response_model=list[ChatMessageResponse],
    summary="Get conversation messages",
)
def get_messages(
    session_id: str,
    limit: int | None = Query(default=None, ge=1, le=500),
    history: ChatHistoryService = Depends(get_chat_history),
) -> list[ChatMessageResponse]:
    return history.get_messages(session_id, limit=limit)


@router.delete(
    "/chat/sessions/{session_id}/messages",
    response_model=ClearConversationResponse,
    summary="Clear a conversation's messages",
)
def clear_messages(
    session_id: str, history: ChatHistoryService = Depends(get_chat_history)
) -> ClearConversationResponse:
    deleted = history.clear_messages(session_id)
    return ClearConversationResponse(session_id=session_id, deleted_messages=deleted)


@router.delete(
    "/chat/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
def delete_session(
    session_id: str, history: ChatHistoryService = Depends(get_chat_history)
) -> Response:
    history.delete_session(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
