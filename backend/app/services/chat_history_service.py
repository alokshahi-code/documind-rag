"""Conversation persistence service."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import delete, func, select

from app.core.exceptions import ChatSessionNotFoundError, ValidationError
from app.database.database import Database
from app.database.models import ChatMessage, ChatSession
from app.schemas.chat import (
    ChatMessageResponse,
    ChatSessionDetail,
    ChatSessionResponse,
    RetrievedChunk,
    SourceReference,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _dump(models: list[SourceReference] | list[RetrievedChunk] | None) -> str | None:
    if models is None:
        return None
    return json.dumps([model.model_dump(mode="json") for model in models], ensure_ascii=False)


def _load_sources(raw: str | None) -> list[SourceReference]:
    if not raw:
        return []
    try:
        return [SourceReference.model_validate(item) for item in json.loads(raw)]
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.warning("Ignoring malformed stored source citations")
        return []


def _load_retrieval(raw: str | None) -> list[RetrievedChunk] | None:
    if not raw:
        return None
    try:
        return [RetrievedChunk.model_validate(item) for item in json.loads(raw)]
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.warning("Ignoring malformed stored retrieval data")
        return None


class ChatHistoryService:
    """CRUD operations for chat sessions and messages."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def create_session(self, title: str = "New conversation") -> ChatSessionResponse:
        if not title.strip():
            title = "New conversation"
        with self.database.session() as session:
            entity = ChatSession(title=title.strip()[:200])
            session.add(entity)
            session.flush()
            session.refresh(entity)
            return ChatSessionResponse(
                id=entity.id,
                title=entity.title,
                created_at=entity.created_at,
                updated_at=entity.updated_at,
                message_count=0,
            )

    def rename_session(self, session_id: str, title: str) -> ChatSessionResponse:
        """Update a conversation title and return the refreshed summary."""
        cleaned = " ".join(title.split())[:200]
        if not cleaned:
            raise ValidationError("Conversation title must not be empty.")
        with self.database.session() as session:
            entity = session.get(ChatSession, session_id)
            if entity is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            entity.title = cleaned
            entity.updated_at = datetime.now(timezone.utc)
            count = session.scalar(
                select(func.count(ChatMessage.id)).where(ChatMessage.session_id == session_id)
            )
            session.flush()
            session.refresh(entity)
            return ChatSessionResponse(
                id=entity.id,
                title=entity.title,
                created_at=entity.created_at,
                updated_at=entity.updated_at,
                message_count=int(count or 0),
            )

    def ensure_session(self, session_id: str | None, question: str) -> ChatSessionResponse:
        """Load an existing session or create one titled from the question."""
        if session_id is None:
            return self.create_session(question[:80] or "New conversation")
        with self.database.session() as session:
            entity = session.get(ChatSession, session_id)
            if entity is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            count = session.scalar(
                select(func.count(ChatMessage.id)).where(ChatMessage.session_id == session_id)
            )
            return ChatSessionResponse(
                id=entity.id,
                title=entity.title,
                created_at=entity.created_at,
                updated_at=entity.updated_at,
                message_count=int(count or 0),
            )

    def list_sessions(self, limit: int = 50) -> list[ChatSessionResponse]:
        limit = max(1, min(limit, 200))
        with self.database.session() as session:
            counts = dict(
                session.execute(
                    select(ChatMessage.session_id, func.count(ChatMessage.id)).group_by(
                        ChatMessage.session_id
                    )
                ).all()
            )
            entities = session.scalars(
                select(ChatSession).order_by(ChatSession.updated_at.desc()).limit(limit)
            ).all()
            return [
                ChatSessionResponse(
                    id=entity.id,
                    title=entity.title,
                    created_at=entity.created_at,
                    updated_at=entity.updated_at,
                    message_count=int(counts.get(entity.id, 0)),
                )
                for entity in entities
            ]

    def get_messages(self, session_id: str, limit: int | None = None) -> list[ChatMessageResponse]:
        with self.database.session() as session:
            if session.get(ChatSession, session_id) is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            statement = (
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at)
            )
            if limit:
                # Fetch the newest messages, then restore chronological order.
                statement = (
                    select(ChatMessage)
                    .where(ChatMessage.session_id == session_id)
                    .order_by(ChatMessage.created_at.desc())
                    .limit(limit)
                )
                messages = list(reversed(session.scalars(statement).all()))
            else:
                messages = session.scalars(statement).all()
            return [self._message_to_response(message) for message in messages]

    def get_session_detail(self, session_id: str) -> ChatSessionDetail:
        with self.database.session() as session:
            entity = session.get(ChatSession, session_id)
            if entity is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            messages = [self._message_to_response(message) for message in entity.messages]
            return ChatSessionDetail(
                id=entity.id,
                title=entity.title,
                created_at=entity.created_at,
                updated_at=entity.updated_at,
                message_count=len(messages),
                messages=messages,
            )

    def history_for_prompt(self, session_id: str, max_turns: int) -> list[dict[str, str]]:
        """Return recent messages (oldest first) for reference resolution."""
        if max_turns <= 0:
            return []
        messages = self.get_messages(session_id, limit=max_turns * 2)
        return [
            {"role": message.role, "content": message.content}
            for message in messages
            if message.role in {"user", "assistant"}
        ]

    def save_exchange(
        self,
        *,
        session_id: str,
        question: str,
        answer: str,
        sources: list[SourceReference],
        retrieval: list[RetrievedChunk] | None,
        provider: str,
        model: str,
        latency_ms: float,
        insufficient_context: bool,
    ) -> str:
        """Persist the user/assistant pair atomically and return assistant message id."""
        with self.database.session() as session:
            chat_session = session.get(ChatSession, session_id)
            if chat_session is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            user_message = ChatMessage(session_id=session_id, role="user", content=question)
            assistant_message = ChatMessage(
                session_id=session_id,
                role="assistant",
                content=answer,
                sources_json=_dump(sources),
                retrieval_json=_dump(retrieval),
                provider=provider,
                model=model,
                latency_ms=latency_ms,
                insufficient_context=insufficient_context,
            )
            session.add_all([user_message, assistant_message])
            chat_session.updated_at = datetime.now(timezone.utc)
            session.flush()
            session.refresh(assistant_message)
            return assistant_message.id

    def delete_session(self, session_id: str) -> None:
        with self.database.session() as session:
            entity = session.get(ChatSession, session_id)
            if entity is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            session.delete(entity)

    def clear_messages(self, session_id: str) -> int:
        with self.database.session() as session:
            entity = session.get(ChatSession, session_id)
            if entity is None:
                raise ChatSessionNotFoundError(f"Chat session '{session_id}' was not found.")
            result = session.execute(
                delete(ChatMessage).where(ChatMessage.session_id == session_id)
            )
            entity.updated_at = datetime.now(timezone.utc)
            return int(result.rowcount or 0)

    @staticmethod
    def _message_to_response(message: ChatMessage) -> ChatMessageResponse:
        return ChatMessageResponse(
            id=message.id,
            role=message.role,  # type: ignore[arg-type]
            content=message.content,
            sources=_load_sources(message.sources_json),
            retrieval=_load_retrieval(message.retrieval_json),
            provider=message.provider,
            model=message.model,
            latency_ms=message.latency_ms,
            insufficient_context=message.insufficient_context,
            created_at=message.created_at,
        )
