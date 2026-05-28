"""Tests for database module.

Tests database connection, session management, and model operations.
"""

import sys
from pathlib import Path
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from sqlalchemy.orm import Session
from sqlalchemy import create_engine, inspect

from backend.database.db import (
    DatabaseManager,
    init_db,
    get_db_session,
    db_session_scope,
)
from backend.database.models import Base, CreditApplication


@pytest.fixture
def temp_db_path():
    """Create temporary database path."""
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / "test.db"
    yield str(temp_path)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def db_manager(temp_db_path):
    """Create initialized DatabaseManager."""
    manager = DatabaseManager(temp_db_path)
    manager.init_db()
    return manager


class TestDatabaseManager:
    """Test class for DatabaseManager."""

    def test_init(self, temp_db_path):
        """Test database manager initialization."""
        manager = DatabaseManager(temp_db_path)
        assert manager.db_path == Path(temp_db_path)
        assert manager.engine is None
        assert manager.SessionLocal is None

    def test_init_db_creates_engine(self, db_manager):
        """Test that init_db creates SQLAlchemy engine."""
        assert db_manager.engine is not None
        assert db_manager.SessionLocal is not None

    def test_init_db_creates_tables(self, db_manager):
        """Test that init_db creates all database tables."""
        inspector = inspect(db_manager.engine)
        tables = inspector.get_table_names()
        assert "credit_applications" in tables

    def test_get_session(self, db_manager):
        """Test getting database session."""
        session = db_manager.get_session()
        assert isinstance(session, Session)
        session.close()

    def test_get_session_without_init(self, temp_db_path):
        """Test getting session before initialization raises error."""
        manager = DatabaseManager(temp_db_path)
        with pytest.raises(RuntimeError, match="Database not initialized"):
            manager.get_session()

    def test_create_tables_without_engine(self, temp_db_path):
        """Test creating tables without engine raises error."""
        manager = DatabaseManager(temp_db_path)
        with pytest.raises(RuntimeError, match="Database not initialized"):
            manager.create_tables()

    def test_session_scope_commit(self, db_manager):
        """Test session scope commits on success."""
        with db_manager.session_scope() as session:
            app = CreditApplication(
                client_data={"test": "data"},
                prediction_result=0.5,
                risk_level="medium",
                credit_decision="approved",
                model_version="test",
            )
            session.add(app)

        # Verify data was committed
        with db_manager.session_scope() as session:
            result = session.query(CreditApplication).first()
            assert result is not None
            assert result.client_data == {"test": "data"}

    def test_session_scope_rollback(self, db_manager):
        """Test session scope rolls back on error."""
        try:
            with db_manager.session_scope() as session:
                app = CreditApplication(
                    client_data={"test": "data"},
                    prediction_result=0.5,
                    risk_level="medium",
                    credit_decision="approved",
                    model_version="test",
                )
                session.add(app)
                raise ValueError("Test error")
        except ValueError:
            pass

        # Verify data was NOT committed
        with db_manager.session_scope() as session:
            result = session.query(CreditApplication).first()
            assert result is None

    def test_close_disposes_engine(self, db_manager):
        """Test closing database connection."""
        db_manager.close()
        assert db_manager.engine is not None

    def test_multiple_sessions(self, db_manager):
        """Test that multiple sessions can be created."""
        session1 = db_manager.get_session()
        session2 = db_manager.get_session()

        assert session1 is not session2
        session1.close()
        session2.close()


class TestGlobalFunctions:
    """Test global database functions."""

    def test_init_db_global(self, temp_db_path):
        """Test global init_db function."""
        manager = init_db(temp_db_path)
        assert manager is not None
        assert manager.engine is not None
        # Note: global db_manager is set by init_db

    def test_get_db_session_without_init(self):
        """Test get_db_session without initialization raises error."""
        # Reset global state
        from backend.database.db import db_manager

        import backend.database.db as db_module

        original_manager = db_module.db_manager
        db_module.db_manager = None

        try:
            with pytest.raises(RuntimeError, match="Database not initialized"):
                get_db_session()
        finally:
            db_module.db_manager = original_manager

    def test_db_session_scope_without_init(self):
        """Test db_session_scope without initialization raises error."""
        from backend.database.db import db_manager

        import backend.database.db as db_module

        original_manager = db_module.db_manager
        db_module.db_manager = None

        try:
            with pytest.raises(RuntimeError, match="Database not initialized"):
                with db_session_scope() as session:
                    pass
        finally:
            db_module.db_manager = original_manager

    def test_db_session_scope_works_with_init(self, temp_db_path):
        """Test db_session_scope works after initialization."""
        init_db(temp_db_path)

        with db_session_scope() as session:
            app = CreditApplication(
                client_data={"test": "data"},
                prediction_result=0.5,
                risk_level="medium",
                credit_decision="approved",
                model_version="test",
            )
            session.add(app)

        # Verify
        with db_session_scope() as session:
            count = session.query(CreditApplication).count()
            assert count == 1


class TestCreditApplicationModel:
    """Test CreditApplication model."""

    def test_model_creation(self):
        """Test creating CreditApplication instance."""
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        app = CreditApplication(
            client_data={"person_age": 30},
            prediction_result=0.5,
            risk_level="medium",
            credit_decision="approved",
            model_version="v1.0",
            feature_importance={"feature1": 0.5},
            timestamp=now,
        )

        assert app.client_data == {"person_age": 30}
        assert app.prediction_result == 0.5
        assert app.risk_level == "medium"
        assert app.credit_decision == "approved"
        assert app.model_version == "v1.0"
        assert app.feature_importance == {"feature1": 0.5}
        assert app.timestamp == now

    def test_model_repr(self):
        """Test model string representation."""
        app = CreditApplication(
            client_data={},
            prediction_result=0.5,
            risk_level="medium",
            credit_decision="approved",
            model_version="v1.0",
        )
        app.id = 1

        repr_str = repr(app)
        assert "CreditApplication" in repr_str
        assert "medium" in repr_str
        assert "approved" in repr_str

    def test_model_to_dict(self, db_manager):
        """Test converting model to dictionary."""
        with db_manager.session_scope() as session:
            app = CreditApplication(
                client_data={"person_age": 30},
                prediction_result=0.123456789,
                risk_level="low",
                credit_decision="approved",
                model_version="v1.0",
                feature_importance={"income": 0.5},
            )
            session.add(app)
            session.flush()

            app_dict = app.to_dict()

            assert app_dict["id"] == app.id
            assert app_dict["client_data"] == {"person_age": 30}
            assert app_dict["prediction_result"] == 0.1235  # Rounded to 4 decimals
            assert app_dict["risk_level"] == "low"
            assert app_dict["credit_decision"] == "approved"
            assert app_dict["model_version"] == "v1.0"
            assert app_dict["feature_importance"] == {"income": 0.5}
            assert "timestamp" in app_dict

    def test_model_to_dict_without_timestamp(self):
        """Test to_dict when timestamp is None."""
        app = CreditApplication(
            client_data={},
            prediction_result=0.5,
            risk_level="medium",
            credit_decision="approved",
            model_version="v1.0",
        )
        app.timestamp = None

        app_dict = app.to_dict()
        assert app_dict["timestamp"] is None


class TestDatabaseEdgeCases:
    """Test edge cases and error handling."""

    def test_concurrent_access(self, db_manager):
        """Test concurrent database access."""
        import threading

        results = []

        def add_application(thread_id):
            with db_manager.session_scope() as session:
                app = CreditApplication(
                    client_data={"thread": thread_id},
                    prediction_result=0.5,
                    risk_level="medium",
                    credit_decision="approved",
                    model_version="test",
                )
                session.add(app)
                results.append(thread_id)

        threads = [
            threading.Thread(target=add_application, args=(i,)) for i in range(5)
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 5

        # Verify all applications were saved
        with db_manager.session_scope() as session:
            count = session.query(CreditApplication).count()
            assert count == 5

    def test_large_data_insertion(self, db_manager):
        """Test inserting large JSON data."""
        large_data = {f"field_{i}": f"value_{i}" * 100 for i in range(100)}

        with db_manager.session_scope() as session:
            app = CreditApplication(
                client_data=large_data,
                prediction_result=0.5,
                risk_level="medium",
                credit_decision="approved",
                model_version="test",
                feature_importance={f"feat_{i}": i / 100 for i in range(100)},
            )
            session.add(app)

        # Verify
        with db_manager.session_scope() as session:
            result = session.query(CreditApplication).first()
            assert len(result.client_data) == 100

    def test_special_characters_in_data(self, db_manager):
        """Test handling special characters in JSON data."""
        special_data = {
            "unicode": "Привет мир 你好世界 🌍",
            "quotes": "Text with \"quotes\" and 'apostrophes'",
            "newlines": "Line 1\nLine 2\r\nLine 3",
            "null_value": None,
            "empty_string": "",
        }

        with db_manager.session_scope() as session:
            app = CreditApplication(
                client_data=special_data,
                prediction_result=0.5,
                risk_level="medium",
                credit_decision="approved",
                model_version="test",
            )
            session.add(app)
            session.flush()
            app_id = app.id

        # Verify
        with db_manager.session_scope() as session:
            result = session.query(CreditApplication).filter_by(id=app_id).first()
            assert result.client_data["unicode"] == "Привет мир 你好世界 🌍"
            assert result.client_data["null_value"] is None
            assert result.client_data["empty_string"] == ""

    def test_very_long_strings(self, db_manager):
        """Test handling very long strings."""
        long_string = "x" * 10000

        with db_manager.session_scope() as session:
            app = CreditApplication(
                client_data={"long_text": long_string},
                prediction_result=0.5,
                risk_level="medium",
                credit_decision="approved",
                model_version="test",
            )
            session.add(app)

        # Verify
        with db_manager.session_scope() as session:
            result = session.query(CreditApplication).first()
            assert len(result.client_data["long_text"]) == 10000

    def test_boundary_values(self, db_manager):
        """Test boundary values for numeric fields."""
        test_cases = [
            ("edge_low", 0.0, "low"),
            ("edge_high", 1.0, "high"),
            ("middle", 0.5, "medium"),
        ]

        with db_manager.session_scope() as session:
            for name, prob, risk in test_cases:
                app = CreditApplication(
                    client_data={"name": name},
                    prediction_result=prob,
                    risk_level=risk,
                    credit_decision="approved",
                    model_version="test",
                )
                session.add(app)

        # Verify
        with db_manager.session_scope() as session:
            for name, prob, risk in test_cases:
                result = (
                    session.query(CreditApplication)
                    .filter(CreditApplication.client_data.contains({"name": name}))
                    .first()
                )
                assert result is not None
                assert abs(result.prediction_result - prob) < 0.0001


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
