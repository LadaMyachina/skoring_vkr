"""Tests for ML model training and evaluation modules."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.training.train import ModelTrainer
from models.training.evaluate import ModelEvaluator


@pytest.fixture
def sample_training_data():
    """Create sample data for model training tests."""
    np.random.seed(42)
    n_samples = 200

    X = pd.DataFrame(
        {
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples),
            "feature_3": np.random.randn(n_samples),
            "feature_4": np.random.randn(n_samples),
        }
    )

    y = pd.Series([0] * 160 + [1] * 40)
    np.random.shuffle(y.values)

    return X, y


@pytest.fixture
def mock_config(tmp_path):
    """Create a mock config file for testing."""
    config_content = """
random_state: 42
cv_folds: 3
test_size: 0.2
paths:
  models: models/inference
"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content)
    return str(config_path)


@pytest.fixture
def trainer(mock_config):
    """Create ModelTrainer instance with mock config."""
    return ModelTrainer(config_path=mock_config)


@pytest.fixture
def evaluator(mock_config):
    """Create ModelEvaluator instance with mock config."""
    return ModelEvaluator(config_path=mock_config)


class TestModelTrainer:
    """Test class for ModelTrainer."""

    def test_init(self, trainer):
        """Test trainer initialization."""
        assert trainer.config is not None
        assert trainer.preprocessor is not None
        assert trainer.imbalance_handler is not None
        assert isinstance(trainer.models, dict)
        assert isinstance(trainer.results, dict)

    def test_load_config(self, trainer):
        """Test configuration loading."""
        assert trainer.config["random_state"] == 42
        assert trainer.config["cv_folds"] == 3
        assert trainer.config["test_size"] == 0.2

    def test_calculate_weight_ratio(self, trainer):
        """Test weight ratio calculation for imbalanced data."""
        y = pd.Series([0, 0, 0, 0, 1, 1])
        ratio = trainer._calculate_weight_ratio(y)
        assert ratio == 2.0

    def test_calculate_weight_ratio_single_class(self, trainer):
        """Test weight ratio with single class."""
        y = pd.Series([0, 0, 0, 0])
        ratio = trainer._calculate_weight_ratio(y)
        assert ratio == 1.0


class TestModelEvaluator:
    """Test class for ModelEvaluator."""

    def test_init(self, evaluator):
        """Test evaluator initialization."""
        assert evaluator.config is not None
        assert evaluator.preprocessor is not None
        assert evaluator.models == {}
        assert evaluator.results == {}

    def test_load_config(self, evaluator):
        """Test configuration loading."""
        assert evaluator.config["random_state"] == 42
        assert evaluator.config["test_size"] == 0.2

    def test_train_test_split_data(self, evaluator, sample_training_data):
        """Test train-test split functionality."""
        X, y = sample_training_data
        evaluator.train_test_split_data(X, y)

        assert evaluator.X_train is not None
        assert evaluator.X_test is not None
        assert evaluator.y_train is not None
        assert evaluator.y_test is not None
        assert len(evaluator.X_train) > len(evaluator.X_test)

    def test_evaluate_model(self, evaluator, sample_training_data):
        """Test model evaluation."""
        X, y = sample_training_data
        evaluator.train_test_split_data(X, y)

        mock_model = Mock()
        mock_model.predict = Mock(return_value=evaluator.y_test.values)
        proba = np.column_stack(
            [np.ones(len(evaluator.y_test)) * 0.7, np.ones(len(evaluator.y_test)) * 0.3]
        )
        mock_model.predict_proba = Mock(return_value=proba)

        metrics = evaluator.evaluate_model(
            "test_model", mock_model, evaluator.X_test, evaluator.y_test
        )

        assert "model_name" in metrics
        assert "roc_auc" in metrics
        assert "pr_auc" in metrics
        assert "recall" in metrics
        assert "precision" in metrics
        assert "f1" in metrics
        assert "confusion_matrix" in metrics

    def test_select_best_model(self, evaluator):
        """Test best model selection."""
        evaluator.results = {
            "model_a": {"roc_auc": 0.9, "recall": 0.8, "f1": 0.85},
            "model_b": {"roc_auc": 0.85, "recall": 0.9, "f1": 0.87},
        }

        best = evaluator.select_best_model()
        assert best in evaluator.results

    def test_select_best_model_empty(self, evaluator):
        """Test best model selection with empty results."""
        with pytest.raises(ValueError):
            evaluator.select_best_model()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
