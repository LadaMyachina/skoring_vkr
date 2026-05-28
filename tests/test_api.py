"""Tests for API endpoints."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import Mock, patch

from backend.api.routes import api_bp
from backend.api.routes import _create_error_response
from backend.api.routes import _create_success_response


class TestResponseHelpers:
    """Test helper functions for API responses."""

    def test_create_success_response(self):
        """Test success response creation."""
        data = {"key": "value", "number": 42}
        response = _create_success_response(data)

        assert response["success"] is True
        assert response["data"] == data

    def test_create_error_response(self):
        """Test error response creation."""
        from flask import Flask

        app = Flask(__name__)
        with app.test_request_context():
            response, status_code = _create_error_response("Test error", 400)

            assert response.json["success"] is False
            assert response.json["error"] == "Test error"
            assert status_code == 400


class TestAPIRoutes:
    """Test API routes."""

    @pytest.fixture
    def app(self):
        """Create Flask app for testing."""
        from flask import Flask

        app = Flask(__name__)
        app.register_blueprint(api_bp)
        app.config["TESTING"] = True

        return app

    @pytest.fixture
    def client(self, app):
        """Create test client."""
        return app.test_client()

    def test_index_endpoint(self, client):
        """Test root endpoint."""
        with patch("backend.api.routes.get_data_service") as mock_data_service:
            mock_service = Mock()
            mock_service.get_statistics.return_value = {
                "total_applications": 10,
                "approved": 7,
                "rejected": 3,
                "low_risk": 5,
                "medium_risk": 3,
                "high_risk": 2,
                "approval_rate": 0.7,
            }
            mock_data_service.return_value = mock_service

            with patch("backend.api.routes.render_template") as mock_render:
                mock_render.return_value = "OK"
                response = client.get("/")

                assert response.status_code == 200

    def test_health_endpoint_healthy(self, client):
        """Test health check endpoint when healthy."""
        with patch("backend.api.routes.get_scoring_service") as mock_scoring, patch(
            "backend.api.routes.get_data_service"
        ) as mock_data:

            mock_scoring.return_value = Mock()
            mock_data.return_value = Mock()

            response = client.get("/health")

            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True
            assert data["data"]["status"] == "healthy"

    def test_health_endpoint_unhealthy(self, client):
        """Test health check endpoint when unhealthy."""
        with patch("backend.api.routes.get_scoring_service") as mock_scoring:
            mock_scoring.side_effect = Exception("Service error")

            response = client.get("/health")

            assert response.status_code == 503
            data = response.get_json()
            assert data["success"] is False

    def test_score_application_no_data(self, client):
        """Test scoring endpoint with no data."""
        with patch("backend.api.routes.get_scoring_service") as mock_scoring:
            mock_service = Mock()
            mock_service.validate_input.return_value = (
                False,
                "No data provided",
            )
            mock_scoring.return_value = mock_service

            response = client.post("/api/score", json={})

            assert response.status_code == 400
            data = response.get_json()
            assert data["success"] is False

    def test_score_application_invalid_data(self, client):
        """Test scoring endpoint with invalid data."""
        with patch("backend.api.routes.get_scoring_service") as mock_scoring:
            mock_service = Mock()
            mock_service.validate_input.return_value = (
                False,
                "Missing required fields",
            )
            mock_scoring.return_value = mock_service

            response = client.post("/api/score", json={"invalid": "data"})

            assert response.status_code == 400
            data = response.get_json()
            assert data["success"] is False

    def test_score_application_success(self, client):
        """Test scoring endpoint with valid data."""
        test_data = {
            "person_age": 30,
            "person_income": 50000,
            "person_home_ownership": "RENT",
            "loan_intent": "PERSONAL",
            "loan_grade": "B",
            "loan_amnt": 10000,
            "loan_int_rate": 10.0,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 5,
            "person_emp_length": 3.0,
            "region": "МОСКВА",
        }

        with patch("backend.api.routes.get_scoring_service") as mock_scoring, patch(
            "backend.api.routes.get_data_service"
        ) as mock_data:

            mock_scoring_service = Mock()
            mock_scoring_service.validate_input.return_value = (True, "")
            mock_scoring_service.explain_prediction.return_value = {
                "prediction": 0,
                "probability_default": 0.2,
                "probability_good": 0.8,
                "risk_level": "low",
                "credit_decision": "approved",
                "model_version": "test_model",
                "feature_contributions": [],
            }
            mock_scoring.return_value = mock_scoring_service

            mock_data_service = Mock()
            mock_data_service.save_application.return_value = 123
            mock_data.return_value = mock_data_service

            response = client.post("/api/score", json=test_data)

            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True
            assert data["data"]["application_id"] == 123

    def test_get_application_api_not_found(self, client):
        """Test get application endpoint when not found."""
        with patch("backend.api.routes.get_data_service") as mock_data:
            mock_service = Mock()
            mock_service.get_application.return_value = None
            mock_data.return_value = mock_service

            response = client.get("/api/application/999")

            assert response.status_code == 404
            data = response.get_json()
            assert data["success"] is False

    def test_get_application_api_success(self, client):
        """Test get application endpoint with valid ID."""
        with patch("backend.api.routes.get_data_service") as mock_data:
            mock_service = Mock()
            mock_service.get_application.return_value = {
                "id": 1,
                "client_data": {},
                "prediction_result": 0.2,
            }
            mock_data.return_value = mock_service

            response = client.get("/api/application/1")

            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True
            assert data["data"]["id"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
