"""Tests for imbalance handling module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.imbalance import ImbalanceHandler


@pytest.fixture
def imbalanced_data():
    """Create imbalanced sample data for testing."""
    np.random.seed(42)
    n_samples = 1000

    # Create features
    X = pd.DataFrame(
        {
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples),
            "feature_3": np.random.randn(n_samples),
        }
    )

    # Create imbalanced target (90% class 0, 10% class 1)
    y = np.array([0] * 900 + [1] * 100)
    np.random.shuffle(y)

    return X, y


@pytest.fixture
def handler():
    """Create ImbalanceHandler instance."""
    return ImbalanceHandler(random_state=42)


class TestImbalanceHandler:
    """Test class for ImbalanceHandler."""

    def test_init(self, handler):
        """Test handler initialization."""
        assert handler.random_state == 42
        assert handler.samplers is not None
        assert "smote" in handler.samplers
        assert "adasyn" in handler.samplers
        assert "random_oversample" in handler.samplers
        assert "random_undersample" in handler.samplers
        assert "smoteenn" in handler.samplers

    def test_apply_smote(self, handler, imbalanced_data):
        """Test SMOTE application."""
        X, y = imbalanced_data
        original_counts = np.bincount(y)

        X_resampled, y_resampled = handler.apply_smote(
            X, y, sampling_ratio=1.0, k_neighbors=5
        )

        resampled_counts = np.bincount(y_resampled)

        # Check that data is balanced
        assert resampled_counts[0] == resampled_counts[1]
        # Check that total samples increased
        assert len(X_resampled) > len(X)
        # Check that feature names preserved
        assert list(X_resampled.columns) == list(X.columns)

    def test_apply_adasyn(self, handler, imbalanced_data):
        """Test ADASYN application."""
        X, y = imbalanced_data

        X_resampled, y_resampled = handler.apply_adasyn(
            X, y, sampling_ratio=1.0, n_neighbors=5
        )

        resampled_counts = np.bincount(y_resampled)

        # Check that minority class increased
        assert resampled_counts[1] > np.bincount(y)[1]
        # Check that feature names preserved
        assert list(X_resampled.columns) == list(X.columns)

    def test_apply_random_oversample(self, handler, imbalanced_data):
        """Test Random Over-sampling."""
        X, y = imbalanced_data

        X_resampled, y_resampled = handler.apply_random_oversample(
            X, y, sampling_ratio=1.0
        )

        resampled_counts = np.bincount(y_resampled)

        # Check that data is balanced
        assert resampled_counts[0] == resampled_counts[1]
        # Check that feature names preserved
        assert list(X_resampled.columns) == list(X.columns)

    def test_apply_random_undersample(self, handler, imbalanced_data):
        """Test Random Under-sampling."""
        X, y = imbalanced_data
        original_counts = np.bincount(y)

        X_resampled, y_resampled = handler.apply_random_undersample(
            X, y, sampling_ratio=0.5
        )

        resampled_counts = np.bincount(y_resampled)

        # Check that majority class decreased
        assert resampled_counts[0] < original_counts[0]
        # Check that minority class unchanged
        assert resampled_counts[1] == original_counts[1]
        # Check that total samples decreased
        assert len(X_resampled) < len(X)
        # Check that feature names preserved
        assert list(X_resampled.columns) == list(X.columns)

    def test_apply_smoteenn(self, handler, imbalanced_data):
        """Test SMOTEENN application."""
        X, y = imbalanced_data

        X_resampled, y_resampled = handler.apply_smoteenn(
            X, y, sampling_ratio=0.5, k_neighbors=5
        )

        resampled_counts = np.bincount(y_resampled)

        # Check that minority class increased
        assert resampled_counts[1] > np.bincount(y)[1]
        # Check that feature names preserved
        assert list(X_resampled.columns) == list(X.columns)

    def test_compare_methods(self, handler, imbalanced_data):
        """Test comparison of multiple methods."""
        X, y = imbalanced_data

        results = handler.compare_methods(X, y)

        # Check that all methods returned results
        assert "smote" in results
        assert "adasyn" in results
        assert "random_oversample" in results
        assert "random_undersample" in results
        assert "smoteenn" in results

        # Check that each result has X and y
        for method_name, (X_res, y_res) in results.items():
            assert isinstance(X_res, pd.DataFrame)
            assert isinstance(y_res, (np.ndarray, pd.Series))

    def test_compare_methods_subset(self, handler, imbalanced_data):
        """Test comparison with subset of methods."""
        X, y = imbalanced_data

        methods = ["smote", "adasyn"]
        results = handler.compare_methods(X, y, methods=methods)

        assert "smote" in results
        assert "adasyn" in results
        assert "random_oversample" not in results

    def test_save_synthetic_data(self, handler, imbalanced_data, tmp_path):
        """Test saving synthetic data."""
        X, y = imbalanced_data

        X_resampled, y_resampled = handler.apply_smote(X, y)

        save_path = tmp_path / "test_smote.csv"
        handler.feature_names = list(X.columns)
        handler.save_synthetic_data(X_resampled, y_resampled, "smote", str(save_path))

        # Check that file was created
        assert save_path.exists()

        # Check that file can be loaded
        loaded_df = pd.read_csv(save_path)
        assert "target" in loaded_df.columns
        assert "method" in loaded_df.columns
        assert loaded_df["method"].iloc[0] == "smote"

    def test_get_class_distribution(self, handler):
        """Test class distribution calculation."""
        y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])

        distribution = handler.get_class_distribution(y)

        assert distribution[0] == 3
        assert distribution[1] == 2
        assert distribution[2] == 4

    def test_with_numpy_arrays(self, handler):
        """Test with numpy arrays instead of DataFrames."""
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = np.array([0] * 90 + [1] * 10)

        X_resampled, y_resampled = handler.apply_smote(X, y)

        # Check that output is numpy array
        assert isinstance(X_resampled, np.ndarray)
        assert isinstance(y_resampled, np.ndarray)
        # Check that data is balanced
        assert np.bincount(y_resampled)[0] == np.bincount(y_resampled)[1]


class TestImbalanceHandlerEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_sampling_ratio(self, handler):
        """Test behavior with invalid sampling ratio."""
        X = pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6]})
        y = np.array([0, 0, 1])

        # Very small dataset might cause issues with k_neighbors
        with pytest.raises(Exception):
            handler.apply_smote(X, y, k_neighbors=5)

    def test_single_class(self, handler):
        """Test behavior with single class."""
        X = pd.DataFrame({"f1": [1, 2, 3, 4, 5], "f2": [5, 4, 3, 2, 1]})
        y = np.array([0, 0, 0, 0, 0])

        # Should raise error when trying to resample single class
        with pytest.raises(Exception):
            handler.apply_smote(X, y)

    def test_compare_methods_with_unknown_method(
        self, handler, imbalanced_data, caplog
    ):
        """Test comparison with unknown method."""
        X, y = imbalanced_data

        results = handler.compare_methods(X, y, methods=["smote", "unknown_method"])

        # Should skip unknown method
        assert "smote" in results
        assert "unknown_method" not in results

    def test_compare_methods_error_handling(self, handler, imbalanced_data):
        """Test error handling in compare_methods."""
        X, y = imbalanced_data

        # Create problematic data that might cause errors
        X_small = X.iloc[:5]
        y_small = np.array([0, 0, 0, 0, 1])

        # Should not crash, might skip methods that fail
        results = handler.compare_methods(X_small, y_small)
        # Some methods might fail with very small data, but should not crash
        assert isinstance(results, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
