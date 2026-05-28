"""Tests for business logic services."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import Mock, patch

from backend.services.scoring_service import (
    ScoringService,
    get_scoring_service,
    reset_scoring_service,
)
from backend.services.data_service import (
    DataService,
    get_data_service,
    reset_data_service,
)


@pytest.fixture
def sample_client_data():
    """Create sample client data for testing."""
    return {
        "person_age": 30,
        "person_income": 50000,
        "person_emp_length": 5,
        "loan_amnt": 10000,
        "loan_int_rate": 5.5,
        "cb_person_cred_hist_length": 5,
        "person_home_ownership": "Аренда",
        "loan_intent": "Личные нужды",
        "loan_grade": "A",
        "cb_person_default_on_file": "Нет",
        "region": "МОСКВА",
    }


class TestScoringService:
    """Test class for ScoringService."""

    @pytest.fixture
    def mock_config_content(self):
        """Create mock config content."""
        return {
            "scoring": {
                "risk_thresholds": {"high": 0.7, "medium": 0.3},
                "credit_decision_threshold": 0.5,
            },
            "paths": {"models": "models/inference"},
        }

    @pytest.fixture
    def scoring_service(self, mock_config_content):
        """Create mocked ScoringService instance."""
        with patch.object(
            ScoringService, "_load_config", return_value=mock_config_content
        ), patch.object(ScoringService, "_load_model"), patch.object(
            ScoringService, "_load_preprocessor"
        ):
            service = ScoringService(config_path="dummy_path")
            return service

    def test_calculate_risk_level_high(self, scoring_service):
        """Test risk level calculation for high risk."""
        assert scoring_service._calculate_risk_level(0.8) == "high"

    def test_calculate_risk_level_medium(self, scoring_service):
        """Test risk level calculation for medium risk."""
        assert scoring_service._calculate_risk_level(0.5) == "medium"

    def test_calculate_risk_level_low(self, scoring_service):
        """Test risk level calculation for low risk."""
        assert scoring_service._calculate_risk_level(0.2) == "low"

    def test_make_decision_approved(self, scoring_service):
        """Test credit decision for approval."""
        assert scoring_service._make_decision(0.3) == "approved"

    def test_make_decision_rejected(self, scoring_service):
        """Test credit decision for rejection."""
        assert scoring_service._make_decision(0.6) == "rejected"

    def test_validate_input_valid(self, scoring_service, sample_client_data):
        """Test input validation with valid data."""
        scoring_service.feature_names = list(sample_client_data.keys())

        is_valid, error = scoring_service.validate_input(sample_client_data)
        assert is_valid is True
        assert error == ""

    def test_validate_input_missing_fields(self, scoring_service):
        """Test input validation with missing fields."""
        scoring_service.feature_names = ["person_age", "person_income"]

        is_valid, error = scoring_service.validate_input({"person_age": 30})
        assert is_valid is False
        assert "Missing required fields" in error

    def test_validate_input_negative_value(self, scoring_service, sample_client_data):
        """Test input validation with negative value."""
        scoring_service.feature_names = list(sample_client_data.keys())

        invalid_data = sample_client_data.copy()
        invalid_data["person_income"] = -1000

        is_valid, error = scoring_service.validate_input(invalid_data)
        assert is_valid is False
        assert "cannot be negative" in error


class TestDataService:
    """Test class for DataService."""

    @pytest.fixture
    def data_service(self):
        """Create DataService instance."""
        return DataService()

    def test_get_statistics_empty(self, data_service):
        """Test get statistics with no applications."""
        with patch("backend.services.data_service.db_session_scope") as mock_scope:
            mock_session = Mock()
            mock_query = Mock()
            mock_query.count.return_value = 0
            mock_query.group_by.return_value.all.return_value = []
            mock_session.query.return_value = mock_query
            mock_scope.return_value.__enter__ = Mock(return_value=mock_session)
            mock_scope.return_value.__exit__ = Mock(return_value=False)

            stats = data_service.get_statistics()

            assert stats["total_applications"] == 0
            assert stats["approval_rate"] == 0.0

    def test_export_to_csv_empty(self, data_service):
        """Test export to CSV with no data."""
        with patch.object(data_service, "get_all_applications", return_value=[]):
            csv_content = data_service.export_to_csv()
            assert csv_content == ""

    def test_export_to_csv_with_data(self, data_service):
        """Test export to CSV with data."""
        mock_applications = [
            {
                "id": 1,
                "timestamp": "2024-01-01T00:00:00",
                "prediction_result": 0.2,
                "risk_level": "low",
                "credit_decision": "approved",
                "model_version": "test",
                "client_data": {"person_age": 30},
            }
        ]

        with patch.object(
            data_service, "get_all_applications", return_value=mock_applications
        ):
            csv_content = data_service.export_to_csv()

            assert "id,timestamp,prediction_result" in csv_content
            assert "person_age" in csv_content


class TestServiceSingletons:
    """Test singleton pattern for services."""

    def test_get_scoring_service_singleton(self):
        """Test that get_scoring_service returns singleton."""
        reset_scoring_service()

        with patch.object(ScoringService, "__init__", return_value=None), patch.object(
            ScoringService, "_load_config", return_value={}
        ), patch.object(ScoringService, "_load_model"), patch.object(
            ScoringService, "_load_preprocessor"
        ):
            service1 = get_scoring_service()
            service2 = get_scoring_service()

            assert service1 is service2

    def test_reset_scoring_service(self):
        """Test reset scoring service."""
        reset_scoring_service()

        with patch.object(ScoringService, "__init__", return_value=None), patch.object(
            ScoringService, "_load_config", return_value={}
        ), patch.object(ScoringService, "_load_model"), patch.object(
            ScoringService, "_load_preprocessor"
        ):
            service1 = get_scoring_service()
            reset_scoring_service()
            service2 = get_scoring_service()

            assert service1 is not service2

    def test_get_data_service_singleton(self):
        """Test that get_data_service returns singleton."""
        reset_data_service()

        service1 = get_data_service()
        service2 = get_data_service()

        assert service1 is service2

    def test_reset_data_service(self):
        """Test reset data service."""
        reset_data_service()

        service1 = get_data_service()
        reset_data_service()
        service2 = get_data_service()

        assert service1 is not service2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
