"""Tests for data preprocessing module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.preprocessing import DataPreprocessor


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    return pd.DataFrame(
        {
            "person_age": [25, 30, 35, 40, 150, 16, 28],
            "person_income": [50000, 60000, 70000, 80000, 55000, 62000, -1000],
            "person_emp_length": [1, 5, 3, 10, 2, 7, 4],
            "loan_amnt": [10000, 15000, 20000, 25000, 12000, 18000, 14000],
            "loan_int_rate": [5.5, 6.0, 6.5, 7.0, 5.8, 6.2, 6.8],
            "cb_person_cred_hist_length": [3, 5, 7, 10, 4, 6, 8],
            "person_home_ownership": [
                "RENT",
                "OWN",
                "MORTGAGE",
                "RENT",
                "OWN",
                "MORTGAGE",
                "RENT",
            ],
            "loan_intent": [
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
                "VENTURE",
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
            ],
            "loan_grade": ["A", "B", "C", "D", "A", "B", "C"],
            "cb_person_default_on_file": ["N", "Y", "N", "Y", "N", "Y", "N"],
            "loan_status": [0, 1, 0, 1, 0, 1, 0],
        }
    )


@pytest.fixture
def preprocessor():
    """Create DataPreprocessor instance."""
    prep = DataPreprocessor()
    return prep


class TestDataPreprocessor:
    """Test class for DataPreprocessor."""

    def test_init(self, preprocessor):
        """Test preprocessor initialization."""
        assert preprocessor.scaler is not None
        assert preprocessor.one_hot_encoder is not None
        assert preprocessor.feature_names is None
        assert "person_home_ownership" in preprocessor.CATEGORICAL_FEATURES
        assert "person_age" in preprocessor.NUMERIC_FEATURES
        assert "person_emp_length" in preprocessor.NUMERIC_FEATURES

    def test_load_data(self, preprocessor, tmp_path):
        """Test data loading from CSV."""
        # Create temporary CSV file
        csv_path = tmp_path / "test_data.csv"
        sample_df = pd.DataFrame(
            {
                "person_age": [25, 30],
                "person_income": [50000, 60000],
                "person_emp_length": [1, 5],
                "loan_amnt": [10000, 15000],
                "loan_int_rate": [5.5, 6.0],
                "cb_person_cred_hist_length": [3, 5],
                "person_home_ownership": ["RENT", "OWN"],
                "loan_intent": ["PERSONAL", "EDUCATION"],
                "loan_grade": ["A", "B"],
                "cb_person_default_on_file": ["N", "Y"],
                "loan_status": [0, 1],
            }
        )
        sample_df.to_csv(csv_path, index=False)

        # Test loading
        loaded_df = preprocessor.load_data(str(csv_path))
        assert len(loaded_df) == 2
        assert list(loaded_df.columns) == list(sample_df.columns)

    def test_clean_data_removes_invalid_ages(self, preprocessor, sample_data):
        """Test that rows with invalid ages are removed."""
        cleaned = preprocessor.clean_data(sample_data)
        assert all(cleaned["person_age"] >= 18)
        assert all(cleaned["person_age"] <= 100)
        assert 150 not in cleaned["person_age"].values
        assert 16 not in cleaned["person_age"].values

    def test_clean_data_removes_negative_income(self, preprocessor, sample_data):
        """Test that rows with negative income are removed."""
        cleaned = preprocessor.clean_data(sample_data)
        assert all(cleaned["person_income"] >= 0)
        assert -1000 not in cleaned["person_income"].values

    def test_clean_data_removes_high_loan_amount(self, preprocessor, sample_data):
        """Test that rows with loan > 10x income are removed."""
        cleaned = preprocessor.clean_data(sample_data)
        # Check that loan_amnt <= 10 * person_income for all rows
        assert all(cleaned["loan_amnt"] <= cleaned["person_income"] * 10)

    def test_encode_categorical_fit(self, preprocessor, sample_data):
        """Test categorical encoding with fit=True."""
        df_clean = preprocessor.clean_data(sample_data)
        df_encoded = preprocessor.encode_categorical(df_clean, fit=True)

        # Check that original categorical columns are removed
        for col in preprocessor.CATEGORICAL_FEATURES:
            assert col not in df_encoded.columns

        # Check that one-hot encoded columns are added
        expected_prefixes = [
            "person_home_ownership_",
            "loan_intent_",
            "loan_grade_",
            "cb_person_default_on_file_",
        ]
        has_encoded = any(
            any(col.startswith(prefix) for col in df_encoded.columns)
            for prefix in expected_prefixes
        )
        assert has_encoded, "One-hot encoded columns should be added"

    def test_encode_categorical_transform(self, preprocessor, sample_data):
        """Test categorical encoding with fit=False."""
        df_clean = preprocessor.clean_data(sample_data)

        # First fit
        preprocessor.encode_categorical(df_clean, fit=True)

        # Then transform same data
        df_encoded = preprocessor.encode_categorical(df_clean, fit=False)

        # Check that original categorical columns are removed
        for col in preprocessor.CATEGORICAL_FEATURES:
            assert col not in df_encoded.columns

    def test_scale_numeric_fit(self, preprocessor, sample_data):
        """Test numeric scaling with fit=True."""
        df_clean = preprocessor.clean_data(sample_data)
        df_encoded = preprocessor.encode_categorical(df_clean, fit=True)
        df_scaled = preprocessor.scale_numeric(df_encoded, fit=True)

        # Check that numeric columns are scaled (mean ≈ 0, std ≈ 1)
        numeric_cols = [
            col for col in preprocessor.NUMERIC_FEATURES if col in df_scaled.columns
        ]
        for col in numeric_cols:
            mean = df_scaled[col].mean()
            std = df_scaled[col].std()
            assert abs(mean) < 2.0  # Should be close to 0
            assert 0.5 < std < 2.0  # Should be close to 1

    def test_preprocess_full_pipeline(self, preprocessor, sample_data):
        """Test full preprocessing pipeline."""
        df_processed = preprocessor.preprocess(sample_data, fit=True)

        # Check that data was cleaned (invalid rows removed)
        # Note: after scaling, values are standardized (mean=0, std=1)
        # so we can't check raw value constraints here
        assert len(df_processed) < len(sample_data)  # Some rows should be removed

        # Check that feature names are set
        assert preprocessor.feature_names is not None
        assert "loan_status" not in preprocessor.feature_names

    def test_get_features_target(self, preprocessor, sample_data):
        """Test separation of features and target."""
        df_processed = preprocessor.preprocess(sample_data, fit=True)
        X, y = preprocessor.get_features_target(df_processed)

        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert "loan_status" not in X.columns
        assert len(X) == len(y)

    def test_train_test_split_data(self, preprocessor, sample_data):
        """Test train-test split functionality."""
        df_processed = preprocessor.preprocess(sample_data, fit=True)
        X, y = preprocessor.get_features_target(df_processed)

        X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(
            X, y, test_size=0.3, random_state=42
        )

        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_save_and_load_preprocessor(self, preprocessor, sample_data, tmp_path):
        """Test saving and loading preprocessor."""
        # Preprocess and save
        preprocessor.preprocess(sample_data, fit=True)
        save_path = tmp_path / "preprocessor.pkl"
        preprocessor.save_preprocessor(str(save_path))

        # Load in new instance
        new_preprocessor = DataPreprocessor()
        new_preprocessor.load_preprocessor(str(save_path))

        # Check that loaded preprocessor has same attributes
        assert new_preprocessor.feature_names == preprocessor.feature_names
        assert new_preprocessor.NUMERIC_FEATURES == preprocessor.NUMERIC_FEATURES
        assert (
            new_preprocessor.CATEGORICAL_FEATURES == preprocessor.CATEGORICAL_FEATURES
        )


class TestDataPreprocessorEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_dataframe(self, preprocessor):
        """Test handling of empty DataFrame."""
        empty_df = pd.DataFrame(
            columns=[
                "person_age",
                "person_income",
                "loan_amnt",
                "loan_int_rate",
                "cb_person_cred_hist_length",
                "loan_status",
            ]
        )
        cleaned = preprocessor.clean_data(empty_df)
        assert len(cleaned) == 0

    def test_dataframe_with_all_missing_values(self, preprocessor):
        """Test handling of DataFrame with all missing values."""
        df_with_na = pd.DataFrame(
            {
                "person_age": [None, None, None],
                "person_income": [None, None, None],
                "person_emp_length": [None, None, None],
                "loan_amnt": [None, None, None],
                "loan_int_rate": [None, None, None],
                "cb_person_cred_hist_length": [None, None, None],
                "loan_status": [0, 1, 0],
            }
        )
        cleaned = preprocessor.clean_data(df_with_na)
        assert len(cleaned) == 0

    def test_single_row(self, preprocessor):
        """Test preprocessing with single row."""
        single_row = pd.DataFrame(
            {
                "person_age": [30],
                "person_income": [60000],
                "person_emp_length": [5],
                "loan_amnt": [15000],
                "loan_int_rate": [6.0],
                "cb_person_cred_hist_length": [5],
                "person_home_ownership": ["RENT"],
                "loan_intent": ["PERSONAL"],
                "loan_grade": ["A"],
                "cb_person_default_on_file": ["N"],
                "loan_status": [0],
            }
        )

        df_processed = preprocessor.preprocess(single_row, fit=True)
        assert len(df_processed) == 1

    def test_unknown_categories_handling(self, preprocessor):
        """Test handling of unknown categories during transform."""
        # First fit on training data
        train_data = pd.DataFrame(
            {
                "person_age": [25, 30, 35],
                "person_income": [50000, 60000, 70000],
                "person_emp_length": [1, 5, 3],
                "loan_amnt": [10000, 15000, 20000],
                "loan_int_rate": [5.5, 6.0, 6.5],
                "cb_person_cred_hist_length": [3, 5, 7],
                "person_home_ownership": ["RENT", "OWN", "MORTGAGE"],
                "loan_intent": ["PERSONAL", "EDUCATION", "MEDICAL"],
                "loan_grade": ["A", "B", "C"],
                "cb_person_default_on_file": ["N", "Y", "N"],
                "loan_status": [0, 1, 0],
            }
        )

        df_train = preprocessor.clean_data(train_data)
        preprocessor.encode_categorical(df_train, fit=True)

        # Now test with new unknown category
        test_data = pd.DataFrame(
            {
                "person_age": [40],
                "person_income": [80000],
                "person_emp_length": [10],
                "loan_amnt": [25000],
                "loan_int_rate": [7.0],
                "loan_percent_income": [0.31],
                "cb_person_cred_hist_length": [10],
                "person_home_ownership": ["UNKNOWN_CATEGORY"],  # Unknown category
                "loan_intent": ["PERSONAL"],
                "loan_grade": ["A"],
                "cb_person_default_on_file": ["N"],
                "loan_status": [0],
            }
        )

        # Should not raise an error
        df_test = preprocessor.clean_data(test_data)
        df_encoded = preprocessor.encode_categorical(df_test, fit=False)

        # Check that original categorical columns are removed
        assert "person_home_ownership" not in df_encoded.columns
        # Check that one-hot encoded columns exist (unknown category is handled gracefully)
        assert any("person_home_ownership_" in col for col in df_encoded.columns)


class TestDataPreprocessorInference:
    """Test inference-time preprocessing behavior (fit=False)."""

    def test_clean_data_inference_keeps_all_rows(self, preprocessor):
        """Test that during inference, all rows are kept and outliers are capped."""
        # Create data with outliers
        inference_data = pd.DataFrame(
            {
                "person_age": [25, 150, 16, 40],  # 150 and 16 are outliers
                "person_income": [50000, 60000, -1000, 70000],  # -1000 is outlier
                "person_emp_length": [1, 5, 3, 10],
                "loan_amnt": [10000, 15000, 20000, 800000],  # 800000 is > 10x income
                "loan_int_rate": [5.5, 6.0, 6.5, 7.0],
                "cb_person_cred_hist_length": [3, 5, 7, 10],
                "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "RENT"],
                "loan_intent": ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE"],
                "loan_grade": ["A", "B", "C", "D"],
                "cb_person_default_on_file": ["N", "Y", "N", "Y"],
                "loan_status": [0, 1, 0, 1],
            }
        )

        # Clean with fit=False (inference mode)
        cleaned = preprocessor.clean_data(inference_data, fit=False)

        # All rows should be preserved
        assert len(cleaned) == len(inference_data)

        # Ages should be capped to valid range
        assert all(cleaned["person_age"] >= 18)
        assert all(cleaned["person_age"] <= 100)
        assert cleaned.loc[1, "person_age"] == 100  # 150 capped to 100
        assert cleaned.loc[2, "person_age"] == 18  # 16 capped to 18

        # Income should be non-negative
        assert all(cleaned["person_income"] >= 0)
        assert cleaned.loc[2, "person_income"] == 0  # -1000 capped to 0

        # Loan amount should be capped to 10x income
        assert all(cleaned["loan_amnt"] <= cleaned["person_income"] * 10)
        max_allowed_loan = cleaned.loc[3, "person_income"] * 10
        assert cleaned.loc[3, "loan_amnt"] == max_allowed_loan

    def test_preprocess_inference_keeps_all_rows(self, preprocessor):
        """Test full preprocessing pipeline during inference keeps all rows."""
        # First fit on training data
        train_data = pd.DataFrame(
            {
                "person_age": [25, 30, 35, 40],
                "person_income": [50000, 60000, 70000, 80000],
                "person_emp_length": [1, 5, 3, 10],
                "loan_amnt": [10000, 15000, 20000, 25000],
                "loan_int_rate": [5.5, 6.0, 6.5, 7.0],
                "cb_person_cred_hist_length": [3, 5, 7, 10],
                "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "RENT"],
                "loan_intent": ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE"],
                "loan_grade": ["A", "B", "C", "D"],
                "cb_person_default_on_file": ["N", "Y", "N", "Y"],
                "loan_status": [0, 1, 0, 1],
            }
        )
        preprocessor.preprocess(train_data, fit=True)

        # Now test inference with outliers
        inference_data = pd.DataFrame(
            {
                "person_age": [25, 150],
                "person_income": [50000, -1000],
                "person_emp_length": [1, 5],
                "loan_amnt": [10000, 800000],
                "loan_int_rate": [5.5, 6.0],
                "cb_person_cred_hist_length": [3, 5],
                "person_home_ownership": ["RENT", "OWN"],
                "loan_intent": ["PERSONAL", "EDUCATION"],
                "loan_grade": ["A", "B"],
                "cb_person_default_on_file": ["N", "Y"],
                "loan_status": [0, 1],
            }
        )

        df_processed = preprocessor.preprocess(inference_data, fit=False)

        # All rows should be preserved during inference
        assert len(df_processed) == len(inference_data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
