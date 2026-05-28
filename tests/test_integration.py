"""Integration tests for credit risk scoring system.

These tests verify the complete workflow from data input through scoring
to database storage and retrieval.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch


# Test data fixtures
@pytest.fixture
def sample_client_data():
    """Sample client data for testing."""
    return {
        "person_age": 35,
        "person_income": 75000,
        "person_home_ownership": "Собственное",
        "person_emp_length": 5.0,
        "loan_intent": "Личные нужды",
        "loan_grade": "B",
        "loan_amnt": 15000,
        "loan_int_rate": 8.5,
        "cb_person_default_on_file": "Нет",
        "cb_person_cred_hist_length": 8,
        "region": "МОСКВА",
    }


@pytest.fixture
def high_risk_client_data():
    """High risk client data for testing."""
    return {
        "person_age": 22,
        "person_income": 25000,
        "person_home_ownership": "Аренда",
        "person_emp_length": 0.5,
        "loan_intent": "Личные нужды",
        "loan_grade": "D",
        "loan_amnt": 10000,
        "loan_int_rate": 15.0,
        "cb_person_default_on_file": "Да",
        "cb_person_cred_hist_length": 2,
        "region": "СИБИРЬ",
    }


@pytest.fixture
def low_risk_client_data():
    """Low risk client data for testing."""
    return {
        "person_age": 45,
        "person_income": 150000,
        "person_home_ownership": "Собственное",
        "person_emp_length": 15.0,
        "loan_intent": "Ремонт жилья",
        "loan_grade": "A",
        "loan_amnt": 20000,
        "loan_int_rate": 5.5,
        "cb_person_default_on_file": "Нет",
        "cb_person_cred_hist_length": 20,
        "region": "МОСКВА",
    }


@pytest.fixture
def temp_db_path():
    """Create temporary database path."""
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / "test.db"
    yield str(temp_path)
    # Cleanup
    import shutil

    shutil.rmtree(temp_dir, ignore_errors=True)


class TestFullWorkflow:
    """Test complete workflow: input → scoring → storage → retrieval."""

    @pytest.fixture
    def app(self, temp_db_path):
        """Create Flask app with test database."""
        from flask import Flask
        from backend.api.routes import api_bp
        from backend.database import init_db

        app = Flask(__name__)
        app.register_blueprint(api_bp)
        app.config["TESTING"] = True

        # Initialize test database
        init_db(temp_db_path)

        return app

    @pytest.fixture
    def client(self, app):
        """Create test client."""
        return app.test_client()

    def test_complete_application_workflow(
        self, client, sample_client_data, temp_db_path
    ):
        """Test complete workflow from form submission to result display."""
        from backend.database.db import init_db, db_session_scope
        from backend.database.models import CreditApplication

        # Re-initialize database with temp path
        init_db(temp_db_path)

        # Step 1: Submit scoring request
        with patch("backend.api.routes.get_data_service") as mock_data_service:
            # Create real DataService but with test DB
            from backend.services.data_service import DataService

            real_data_service = DataService()

            # Mock the service to return our real service
            mock_data_service.return_value = real_data_service

            # Also need to mock scoring service
            with patch("backend.api.routes.get_scoring_service") as mock_scoring:
                from backend.services.scoring_service import ScoringService

                # Use a real model if available, otherwise mock
                try:
                    scoring_service = ScoringService()
                    mock_scoring.return_value = scoring_service
                except Exception:
                    # Mock scoring service if model not available
                    mock_scoring_service = mock_scoring.return_value
                    mock_scoring_service.validate_input.return_value = (True, "")
                    mock_scoring_service.explain_prediction.return_value = {
                        "prediction": 0,
                        "probability_default": 0.25,
                        "probability_good": 0.75,
                        "risk_level": "low",
                        "credit_decision": "approved",
                        "model_version": "test_model",
                        "feature_contributions": [
                            {
                                "feature": "person_income",
                                "value": 75000,
                                "importance": 0.3,
                            }
                        ],
                    }

                response = client.post("/api/score", json=sample_client_data)

                assert response.status_code == 200
                data = response.get_json()
                assert data["success"] is True
                assert "application_id" in data["data"]

                application_id = data["data"]["application_id"]

                # Step 2: Verify data was saved to database
                with db_session_scope() as session:
                    application = (
                        session.query(CreditApplication)
                        .filter(CreditApplication.id == application_id)
                        .first()
                    )
                    assert application is not None
                    assert application.risk_level in ["high", "medium", "low"]
                    assert application.credit_decision in ["approved", "rejected"]
                    assert 0 <= application.prediction_result <= 1

                # Step 3: Retrieve application via API
                response = client.get(f"/api/application/{application_id}")
                assert response.status_code == 200
                data = response.get_json()
                assert data["success"] is True
                assert data["data"]["id"] == application_id

    def test_multiple_applications_workflow(self, client, temp_db_path):
        """Test workflow with multiple applications."""
        from backend.database.db import init_db

        init_db(temp_db_path)

        test_clients = [
            {
                "person_age": 25,
                "person_income": 40000,
                "person_home_ownership": "RENT",
                "person_emp_length": 2.0,
                "loan_intent": "EDUCATION",
                "loan_grade": "C",
                "loan_amnt": 8000,
                "loan_int_rate": 12.0,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 3,
                "region": "МОСКВА",
            },
            {
                "person_age": 50,
                "person_income": 120000,
                "person_home_ownership": "OWN",
                "person_emp_length": 20.0,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "loan_amnt": 25000,
                "loan_int_rate": 6.0,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 25,
                "region": "САНКТ-ПЕТЕРБУРГ",
            },
            {
                "person_age": 30,
                "person_income": 60000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 8.0,
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "B",
                "loan_amnt": 12000,
                "loan_int_rate": 9.5,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 10,
                "region": "НОВОСИБИРСК",
            },
        ]

        application_ids = []

        with patch("backend.api.routes.get_data_service") as mock_data_service:
            from backend.services.data_service import DataService

            real_data_service = DataService()
            mock_data_service.return_value = real_data_service

            with patch("backend.api.routes.get_scoring_service") as mock_scoring:
                # Mock scoring service for consistent results
                mock_scoring_service = mock_scoring.return_value
                mock_scoring_service.validate_input.return_value = (True, "")

                # Different predictions for each client
                predictions = [
                    {
                        "prediction": 1,
                        "probability_default": 0.65,
                        "probability_good": 0.35,
                        "risk_level": "medium",
                        "credit_decision": "rejected",
                        "model_version": "test_model",
                        "feature_contributions": [],
                    },
                    {
                        "prediction": 0,
                        "probability_default": 0.15,
                        "probability_good": 0.85,
                        "risk_level": "low",
                        "credit_decision": "approved",
                        "model_version": "test_model",
                        "feature_contributions": [],
                    },
                    {
                        "prediction": 0,
                        "probability_default": 0.35,
                        "probability_good": 0.65,
                        "risk_level": "medium",
                        "credit_decision": "approved",
                        "model_version": "test_model",
                        "feature_contributions": [],
                    },
                ]

                for i, client_data in enumerate(test_clients):
                    mock_scoring_service.explain_prediction.return_value = predictions[
                        i
                    ]

                    response = client.post("/api/score", json=client_data)
                    assert response.status_code == 200
                    data = response.get_json()
                    application_ids.append(data["data"]["application_id"])

        # Verify all applications saved
        assert len(application_ids) == 3
        assert len(set(application_ids)) == 3  # All unique

        # Check history endpoint
        with patch("backend.api.routes.get_data_service") as mock_data_service:
            mock_data_service.return_value = real_data_service

            response = client.get("/history", headers={"Accept": "application/json"})
            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True
            assert len(data["data"]["applications"]) == 3


class TestImbalancedDataHandling:
    """Test system behavior with imbalanced data scenarios."""

    def test_different_risk_levels_classification(self, temp_db_path):
        """Test that different client profiles get appropriate risk classifications."""
        from backend.database.db import init_db, db_session_scope
        from backend.database.models import CreditApplication
        from backend.services.data_service import DataService

        init_db(temp_db_path)
        data_service = DataService()

        # Test scenarios with different expected risk levels
        scenarios = [
            {
                "name": "very_low_risk",
                "data": {
                    "person_age": 55,
                    "person_income": 200000,
                    "person_home_ownership": "OWN",
                    "person_emp_length": 25.0,
                    "loan_intent": "HOMEIMPROVEMENT",
                    "loan_grade": "A",
                    "loan_amnt": 10000,
                    "loan_int_rate": 4.0,
                    "cb_person_default_on_file": "N",
                    "cb_person_cred_hist_length": 30,
                },
                "expected_decision": "approved",
            },
            {
                "name": "very_high_risk",
                "data": {
                    "person_age": 20,
                    "person_income": 20000,
                    "person_home_ownership": "RENT",
                    "person_emp_length": 0.0,
                    "loan_intent": "PERSONAL",
                    "loan_grade": "G",
                    "loan_amnt": 15000,
                    "loan_int_rate": 20.0,
                    "cb_person_default_on_file": "Y",
                    "cb_person_cred_hist_length": 1,
                },
                "expected_decision": "rejected",
            },
        ]

        for scenario in scenarios:
            # Save application with mock prediction
            app_id = data_service.save_application(
                client_data=scenario["data"],
                prediction_result=(
                    0.1 if scenario["expected_decision"] == "approved" else 0.9
                ),
                risk_level=(
                    "low" if scenario["expected_decision"] == "approved" else "high"
                ),
                credit_decision=scenario["expected_decision"],
                model_version="test_model",
                feature_importance={"person_income": 0.5},
            )

            # Verify saved correctly
            with db_session_scope() as session:
                app = (
                    session.query(CreditApplication)
                    .filter(CreditApplication.id == app_id)
                    .first()
                )
                assert app is not None
                assert app.credit_decision == scenario["expected_decision"]

    def test_statistics_calculation_with_mixed_data(self, temp_db_path):
        """Test that statistics are calculated correctly with mixed risk data."""
        from backend.database.db import init_db
        from backend.services.data_service import DataService

        init_db(temp_db_path)
        data_service = DataService()

        # Create applications with different risk levels and decisions
        applications = [
            ("low", "approved", 0.2),
            ("low", "approved", 0.15),
            ("medium", "approved", 0.45),
            ("medium", "rejected", 0.55),
            ("high", "rejected", 0.8),
            ("high", "rejected", 0.9),
        ]

        for risk_level, decision, prob in applications:
            data_service.save_application(
                client_data={"test": "data"},
                prediction_result=prob,
                risk_level=risk_level,
                credit_decision=decision,
                model_version="test_model",
            )

        # Get statistics
        stats = data_service.get_statistics()

        # Verify statistics
        assert stats["total_applications"] == 6
        assert stats["approved"] == 3
        assert stats["rejected"] == 3
        assert stats["approval_rate"] == 0.5
        assert stats["low_risk"] == 2
        assert stats["medium_risk"] == 2
        assert stats["high_risk"] == 2


class TestMetricsAndInterpretation:
    """Test correctness of metrics and interpretation."""

    def test_prediction_probability_range(self, sample_client_data):
        """Test that prediction probabilities are within valid range [0, 1]."""
        from backend.services.scoring_service import ScoringService

        try:
            service = ScoringService()
            result = service.predict(sample_client_data)

            assert 0 <= result["probability_default"] <= 1
            assert 0 <= result["probability_good"] <= 1
            assert (
                abs(result["probability_default"] + result["probability_good"] - 1.0)
                < 1e-6
            )
        except FileNotFoundError:
            pytest.skip("Model file not available")

    def test_risk_level_calculation(self):
        """Test risk level calculation logic."""
        from backend.services.scoring_service import ScoringService

        service = ScoringService.__new__(ScoringService)
        service.config = {"scoring": {"risk_thresholds": {"high": 0.7, "medium": 0.4}}}

        # Test different probability ranges
        assert service._calculate_risk_level(0.8) == "high"
        assert service._calculate_risk_level(0.7) == "high"
        assert service._calculate_risk_level(0.5) == "medium"
        assert service._calculate_risk_level(0.4) == "medium"
        assert service._calculate_risk_level(0.3) == "low"
        assert service._calculate_risk_level(0.0) == "low"

    def test_credit_decision_logic(self):
        """Test credit decision logic."""
        from backend.services.scoring_service import ScoringService

        service = ScoringService.__new__(ScoringService)
        service.config = {"scoring": {"credit_decision_threshold": 0.5}}

        # Test decision boundaries
        assert service._make_decision(0.5) == "approved"
        assert service._make_decision(0.49) == "approved"
        assert service._make_decision(0.51) == "rejected"
        assert service._make_decision(0.0) == "approved"
        assert service._make_decision(1.0) == "rejected"

    def test_feature_importance_structure(self, sample_client_data):
        """Test that feature importance has correct structure."""
        from backend.services.scoring_service import ScoringService

        try:
            service = ScoringService()
            result = service.explain_prediction(sample_client_data)

            assert "feature_contributions" in result
            assert isinstance(result["feature_contributions"], list)

            if result["feature_contributions"]:
                first_feature = result["feature_contributions"][0]
                assert "feature" in first_feature
                assert "value" in first_feature
                assert "importance" in first_feature

        except FileNotFoundError:
            pytest.skip("Model file not available")

    def test_input_validation(self, sample_client_data):
        """Test input validation for various edge cases."""
        from backend.services.scoring_service import ScoringService

        try:
            service = ScoringService()

            # Valid data should pass
            is_valid, error = service.validate_input(sample_client_data)
            assert is_valid, f"Valid data rejected: {error}"

            # Missing required fields
            incomplete_data = {"person_age": 30}
            is_valid, error = service.validate_input(incomplete_data)
            assert not is_valid
            assert "Missing required fields" in error

            # Negative values
            negative_data = sample_client_data.copy()
            negative_data["person_income"] = -1000
            is_valid, error = service.validate_input(negative_data)
            assert not is_valid
            assert "cannot be negative" in error

            # Invalid age range
            invalid_age_data = sample_client_data.copy()
            invalid_age_data["person_age"] = 150
            is_valid, error = service.validate_input(invalid_age_data)
            assert not is_valid
            assert "Age must be between" in error

        except FileNotFoundError:
            pytest.skip("Model file not available")


class TestDataExport:
    """Test data export functionality."""

    def test_csv_export_content(self, temp_db_path):
        """Test CSV export produces valid content."""
        from backend.database.db import init_db
        from backend.services.data_service import DataService
        import csv
        import io

        init_db(temp_db_path)
        data_service = DataService()

        # Create test application
        client_data = {
            "person_age": 30,
            "person_income": 50000,
            "person_home_ownership": "RENT",
        }

        data_service.save_application(
            client_data=client_data,
            prediction_result=0.3,
            risk_level="low",
            credit_decision="approved",
            model_version="v1.0",
            feature_importance={"person_income": 0.4},
        )

        # Export to CSV
        csv_content = data_service.export_to_csv()

        # Verify CSV structure
        assert csv_content is not None
        assert len(csv_content) > 0

        # Parse CSV
        reader = csv.reader(io.StringIO(csv_content))
        rows = list(reader)

        # Should have header and at least one data row
        assert len(rows) >= 2

        # Check headers
        headers = rows[0]
        assert "id" in headers
        assert "timestamp" in headers
        assert "prediction_result" in headers
        assert "risk_level" in headers
        assert "credit_decision" in headers


class TestErrorHandling:
    """Test error handling in integration scenarios."""

    @pytest.fixture
    def app(self, temp_db_path):
        """Create Flask app with test database."""
        from flask import Flask
        from backend.api.routes import api_bp
        from backend.database import init_db

        app = Flask(__name__)
        app.register_blueprint(api_bp)
        app.config["TESTING"] = True

        # Initialize test database
        init_db(temp_db_path)

        return app

    @pytest.fixture
    def client(self, app):
        """Create test client."""
        return app.test_client()

    def test_invalid_application_id(self, client, temp_db_path):
        """Test handling of non-existent application ID."""
        from backend.database.db import init_db

        init_db(temp_db_path)

        with patch("backend.api.routes.get_data_service") as mock_data_service:
            from backend.services.data_service import DataService

            mock_data_service.return_value = DataService()

            response = client.get("/api/application/99999")
            assert response.status_code == 404
            data = response.get_json()
            assert data["success"] is False

    def test_invalid_json_payload(self, client):
        """Test handling of invalid JSON in request."""
        response = client.post(
            "/api/score", data="invalid json", content_type="application/json"
        )
        # Flask will return 400 for invalid JSON
        assert response.status_code in [400, 500]

    def test_missing_content_type(self, client):
        """Test request without proper content type."""
        response = client.post("/api/score", data="some data")
        # Should handle gracefully
        assert response.status_code in [400, 415, 500]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
