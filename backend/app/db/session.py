from collections.abc import Generator
from contextlib import contextmanager
from threading import Lock

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.settings import settings

_engine_lock = Lock()
_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Create or return the lazily initialized SQLAlchemy Engine with pooling."""
    global _engine, _session_factory
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = create_engine(
                    settings.get_database_url(),
                    connect_args={"connect_timeout": settings.db_connect_timeout},
                    pool_pre_ping=True,
                    pool_size=settings.db_pool_size,
                    max_overflow=settings.db_max_overflow,
                    pool_timeout=settings.db_pool_timeout,
                    pool_recycle=settings.db_pool_recycle,
                    echo=settings.db_echo,
                    future=True,
                )
                _session_factory = sessionmaker(
                    bind=_engine,
                    autocommit=False,
                    autoflush=False,
                    expire_on_commit=False,
                    class_=Session,
                )
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the configured sessionmaker, initializing the engine if needed."""
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory


def reset_engine() -> None:
    """Dispose the active engine (useful for tests or configuration reloads)."""
    global _engine, _session_factory
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _session_factory = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transaction-safe SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional context manager for scripts and background workers."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_health() -> dict[str, object]:
    """Verify live PostgreSQL connectivity and pgvector extension availability."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            vector_installed = bool(
                conn.execute(
                    text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
                ).scalar()
            )
        if not vector_installed:
            return {
                "status": "unhealthy",
                "connected": True,
                "pgvector_enabled": False,
                "detail": "Required pgvector extension is not enabled.",
            }
        return {
            "status": "ok",
            "connected": True,
            "pgvector_enabled": True,
        }
    except (RuntimeError, SQLAlchemyError):
        # Never surface raw driver exceptions, DSNs, or credentials in health payloads.
        return {
            "status": "unhealthy",
            "connected": False,
            "pgvector_enabled": False,
            "detail": "Database connection unavailable.",
        }
