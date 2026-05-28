"""Database connection and session management."""

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.database.models import Base

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manager for database connections and operations.

    Attributes:
        engine: SQLAlchemy engine instance
        SessionLocal: Session maker factory
        db_path: Path to the SQLite database file
    """

    def __init__(self, db_path: str = "backend/database/credit_risk.db"):
        """Initialize database manager.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.engine: Optional[Engine] = None
        self.SessionLocal: Optional[sessionmaker[Session]] = None

    def init_db(self) -> None:
        """Initialize database connection and create tables."""
        # Ensure directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Create engine
        db_url = f"sqlite:///{self.db_path}"
        self.engine = create_engine(
            db_url,
            echo=False,
            connect_args={"check_same_thread": False},
        )

        # Create session factory
        self.SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=self.engine
        )

        # Create all tables
        self.create_tables()

        logger.info(f"Database initialized at {self.db_path}")

    def create_tables(self) -> None:
        """Create all database tables."""
        if self.engine is None:
            raise RuntimeError("Database not initialized. Call init_db() first.")

        Base.metadata.create_all(bind=self.engine)
        # Add shap_contributions column for existing databases
        try:
            with self.engine.connect() as conn:
                conn.execute(
                    __import__("sqlalchemy").text(
                        "ALTER TABLE credit_applications ADD COLUMN shap_contributions JSON"
                    )
                )
                conn.commit()
        except Exception:
            pass  # Column already exists
        logger.info("Database tables created successfully")

    def get_session(self) -> Session:
        """Get a new database session.

        Returns:
            New SQLAlchemy session

        Raises:
            RuntimeError: If database not initialized
        """
        if self.SessionLocal is None:
            raise RuntimeError("Database not initialized. Call init_db() first.")

        return self.SessionLocal()

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional scope around a series of operations.

        Yields:
            SQLAlchemy session

        Example:
            with db_manager.session_scope() as session:
                application = session.query(CreditApplication).first()
        """
        session = self.get_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database transaction failed: {e}")
            raise
        finally:
            session.close()

    def close(self) -> None:
        """Close database connection."""
        if self.engine:
            self.engine.dispose()
            logger.info("Database connection closed")


# Global database manager instance
db_manager: Optional[DatabaseManager] = None


def init_db(
    db_path: str = "backend/database/credit_risk.db",
) -> DatabaseManager:
    """Initialize global database manager.

    Args:
        db_path: Path to SQLite database file

    Returns:
        Initialized database manager
    """
    global db_manager
    db_manager = DatabaseManager(db_path)
    db_manager.init_db()
    return db_manager


def get_db_session() -> Session:
    """Get database session from global manager.

    Returns:
        Database session

    Raises:
        RuntimeError: If database not initialized
    """
    if db_manager is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return db_manager.get_session()


@contextmanager
def db_session_scope() -> Generator[Session, None, None]:
    """Get transactional scope for database operations.

    Yields:
        SQLAlchemy session

    Example:
        with db_session_scope() as session:
            applications = session.query(CreditApplication).all()
    """
    if db_manager is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")

    with db_manager.session_scope() as session:
        yield session
