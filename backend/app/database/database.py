"""SQLite persistence layer (SQLAlchemy 2.x)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.utils.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Database:
    """Small wrapper around a SQLite engine and session factory."""

    def __init__(self, sqlite_path: Path, *, echo: bool = False) -> None:
        self.path = Path(sqlite_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(
            f"sqlite:///{self.path.as_posix()}",
            echo=echo,
            future=True,
            connect_args={"check_same_thread": False, "timeout": 30},
            pool_pre_ping=True,
        )
        self._session_factory = sessionmaker(
            bind=self.engine, autoflush=False, expire_on_commit=False
        )
        self._configure_engine()

    def _configure_engine(self) -> None:
        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:  # noqa: ANN001
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

    def initialize(self) -> None:
        """Create tables if they do not exist."""
        # Import models for side-effect registration before create_all.
        from app.database import models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)
        logger.info("Database initialized", extra={"path": str(self.path)})

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a session and guarantee commit/rollback/close semantics."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def ping(self) -> bool:
        """Return ``True`` when the database responds to a trivial query."""
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:  # pragma: no cover - depends on runtime state
            logger.exception("Database health check failed")
            return False

    def dispose(self) -> None:
        """Release pooled connections."""
        self.engine.dispose()
