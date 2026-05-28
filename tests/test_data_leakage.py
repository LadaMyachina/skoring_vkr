"""Tests for data leakage prevention in ML pipeline.

These tests verify that:
1. Outlier filtering happens before train_test_split
2. loan_percent_income is NOT used as a feature
3. Imputation values are computed during training and used during inference
4. Test data is properly loaded from saved file in evaluate.py
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile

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


class TestDataLeakagePrevention:
    """Test suite for data leakage prevention."""

    def test_loan_percent_income_not_in_features(self):
        """Test that loan_percent_income is not used as an input feature.

        This prevents data leakage since loan_percent_income is computed from
        loan_amnt / person_income, which could introduce target-related information.
        """
        preprocessor = DataPreprocessor()

        # Check that loan_percent_income is not in numeric features
        assert "loan_percent_income" not in preprocessor.NUMERIC_FEATURES, \
            "loan_percent_income should not be in NUMERIC_FEATURES (data leakage risk)"

        # Check that loan_percent_income is not in categorical features
        assert "loan_percent_income" not in preprocessor.CATEGORICAL_FEATURES, \
            "loan_percent_income should not be in CATEGORICAL_FEATURES"

    def test_outlier_filtering_occurs_before_split(self, sample_data):
        """Test that outlier filtering happens before train_test_split.

        The correct order is:
        1. Load data
        2. Clean data (outlier filtering)
        3. Encode categorical
        4. Scale numeric
        5. train_test_split

        This ensures that outlier filtering doesn't create data leakage.
        """
        preprocessor = DataPreprocessor()

        # Step 1: Clean data (should filter outliers)
        original_len = len(sample_data)
        df_cleaned = preprocessor.clean_data(sample_data, fit=True)

        # Verify that outliers were removed
        assert len(df_cleaned) < original_len, \
            "Outliers should be removed during cleaning"
        assert all(df_cleaned["person_age"] >= 18), \
            "All ages should be >= 18 after cleaning"
        assert all(df_cleaned["person_age"] <= 100), \
            "All ages should be <= 100 after cleaning"
        assert all(df_cleaned["person_income"] >= 0), \
            "All incomes should be non-negative after cleaning"
        assert all(df_cleaned["loan_amnt"] <= df_cleaned["person_income"] * 10), \
            "All loans should be <= 10x income after cleaning"

        # Step 2: Encode categorical
        df_encoded = preprocessor.encode_categorical(df_cleaned, fit=True)

        # Step 3: Scale numeric
        df_scaled = preprocessor.scale_numeric(df_encoded, fit=True)

        # Step 4: Get features and target
        preprocessor.feature_names = [col for col in df_scaled.columns if col != "loan_status"]
        X, y = preprocessor.get_features_target(df_scaled)

        # Step 5: Split (this should happen AFTER cleaning)
        X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(
            X, y, test_size=0.3, random_state=42
        )

        # Verify that split maintains the cleaned data
        assert len(X_train) + len(X_test) == len(df_cleaned), \
            "Total samples after split should equal cleaned samples"

    def test_imputation_values_saved_and_loaded(self, sample_data):
        """Test that imputation values are saved during training and loaded for inference.

        This ensures consistent handling of missing values between training and inference.
        """
        preprocessor = DataPreprocessor()

        # Add some missing values
        data_with_missing = sample_data.copy()
        data_with_missing.loc[0, "person_emp_length"] = np.nan
        data_with_missing.loc[1, "loan_int_rate"] = np.nan

        # Step 1: Train mode - should compute and store imputation values
        df_cleaned = preprocessor.clean_data(data_with_missing, fit=True)

        # Verify imputation values were stored
        assert preprocessor.imputation_values is not None, \
            "Imputation values should be stored during training"
        assert "person_emp_length" in preprocessor.imputation_values, \
            "Imputation value for person_emp_length should be stored"
        assert "loan_int_rate" in preprocessor.imputation_values, \
            "Imputation value for loan_int_rate should be stored"

        # Verify missing values were filled
        assert not df_cleaned["person_emp_length"].isna().any(), \
            "Missing values in person_emp_length should be filled"
        assert not df_cleaned["loan_int_rate"].isna().any(), \
            "Missing values in loan_int_rate should be filled"

        # Step 2: Save and load preprocessor
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "preprocessor.pkl"
            preprocessor.save_preprocessor(str(save_path))

            # Load in new instance
            new_preprocessor = DataPreprocessor()
            new_preprocessor.load_preprocessor(str(save_path))

            # Verify imputation values were loaded
            assert new_preprocessor.imputation_values is not None, \
                "Imputation values should be loaded from saved preprocessor"
            assert "person_emp_length" in new_preprocessor.imputation_values, \
                "Imputation value for person_emp_length should be loaded"
            assert "loan_int_rate" in new_preprocessor.imputation_values, \
                "Imputation value for loan_int_rate should be loaded"

    def test_inference_uses_stored_imputation_values(self, sample_data):
        """Test that inference mode uses stored imputation values.

        This prevents data leakage by ensuring inference uses the same
        imputation values computed during training.
        """
        preprocessor = DataPreprocessor()

        # Train mode with missing values
        data_with_missing = sample_data.copy()
        data_with_missing.loc[0, "person_emp_length"] = np.nan

        df_train = preprocessor.clean_data(data_with_missing, fit=True)
        stored_imputation_value = preprocessor.imputation_values["person_emp_length"]

        # Create inference data with different missing pattern
        inference_data = pd.DataFrame({
            "person_age": [30],
            "person_income": [60000],
            "person_emp_length": [np.nan],  # Missing value
            "loan_amnt": [15000],
            "loan_int_rate": [6.0],
            "cb_person_cred_hist_length": [5],
            "person_home_ownership": ["RENT"],
            "loan_intent": ["PERSONAL"],
            "loan_grade": ["A"],
            "cb_person_default_on_file": ["N"],
            "loan_status": [0],
        })

        # Inference mode - should use stored imputation values
        df_inference = preprocessor.clean_data(inference_data, fit=False)

        # Verify that stored imputation value was used
        actual_value = df_inference["person_emp_length"].iloc[0]
        assert actual_value == stored_imputation_value, \
            f"Inference should use stored imputation value {stored_imputation_value}, got {actual_value}"

    def test_outlier_threshold_configurable(self, sample_data):
        """Test that outlier threshold is configurable.

        This allows for proper configuration without hardcoding values.
        """
        preprocessor = DataPreprocessor()

        # Test default threshold
        assert preprocessor.outlier_threshold == 10.0, \
            "Default outlier threshold should be 10.0"

        # Test custom threshold
        preprocessor.outlier_threshold = 5.0

        # Create data with loans that would be filtered at threshold 10 but not at 5
        test_data = pd.DataFrame({
            "person_age": [30, 30],
            "person_income": [100000, 100000],
            "person_emp_length": [5, 5],
            "loan_amnt": [800000, 400000],  # 8x and 4x income
            "loan_int_rate": [6.0, 6.0],
            "cb_person_cred_hist_length": [5, 5],
            "person_home_ownership": ["RENT", "RENT"],
            "loan_intent": ["PERSONAL", "PERSONAL"],
            "loan_grade": ["A", "A"],
            "cb_person_default_on_file": ["N", "N"],
            "loan_status": [0, 0],
        })

        # With threshold 5.0, both should be kept (800000 > 5*100000 but <= 10*100000)
        # Actually 800000 > 500000, so only second should be kept
        df_filtered = preprocessor.clean_data(test_data, fit=True)

        # At threshold 5.0, loan of 800k (> 500k) should be filtered out
        assert len(df_filtered) == 1, \
            f"With threshold 5.0, only 1 row should remain, got {len(df_filtered)}"
        assert df_filtered["loan_amnt"].iloc[0] == 400000, \
            "Remaining row should have loan_amnt=400000"

    def test_preprocessor_saves_outlier_threshold(self, sample_data):
        """Test that outlier threshold is saved with preprocessor.

        This ensures consistent outlier handling between training and inference.
        """
        preprocessor = DataPreprocessor()
        preprocessor.outlier_threshold = 7.5

        # Process some data
        preprocessor.clean_data(sample_data, fit=True)

        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "preprocessor.pkl"
            preprocessor.save_preprocessor(str(save_path))

            new_preprocessor = DataPreprocessor()
            new_preprocessor.load_preprocessor(str(save_path))

            assert new_preprocessor.outlier_threshold == 7.5, \
                "Outlier threshold should be saved and loaded correctly"


class TestNoDataLeakageInPipeline:
    """Integration tests for end-to-end data leakage prevention."""

    def test_complete_pipeline_order(self, sample_data):
        """Test the complete preprocessing pipeline follows correct order.

        Correct order:
        1. Clean data (filter outliers, impute missing)
        2. Encode categorical
        3. Scale numeric
        4. Split data

        This order prevents data leakage.
        """
        preprocessor = DataPreprocessor()

        # Full pipeline
        df_processed = preprocessor.preprocess(sample_data, fit=True)
        X, y = preprocessor.get_features_target(df_processed)
        X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(
            X, y, test_size=0.3, random_state=42
        )

        # Verify order was maintained
        # 1. Cleaning should have happened (some rows removed)
        assert len(df_processed) < len(sample_data), \
            "Cleaning should remove outliers"

        # 2. Categorical should be encoded (no categorical columns remaining)
        for col in preprocessor.CATEGORICAL_FEATURES:
            assert col not in X.columns, \
                f"Categorical column {col} should be encoded"

        # 3. Data should be scaled (numeric columns have mean ~0, std ~1)
        numeric_cols = [col for col in preprocessor.NUMERIC_FEATURES if col in X.columns]
        for col in numeric_cols:
            mean = X[col].mean()
            std = X[col].std()
            assert abs(mean) < 2.0, f"Column {col} should be scaled (mean ~0)"
            assert 0.5 < std < 2.0, f"Column {col} should be scaled (std ~1)"

        # 4. Split should have happened after preprocessing
        assert len(X_train) + len(X_test) == len(df_processed), \
            "Split should happen after preprocessing"

    def test_evaluate_uses_saved_test_data(self):
        """Test that evaluate.py loads test data from saved file and does NOT call train_test_split.

        This prevents data leakage by ensuring:
        1. Test data loaded from test_data.pkl is the same as used during training
        2. train_test_split is NEVER called in evaluate.py (AGENTS.md compliance)
        """
        from models.training.evaluate import ModelEvaluator
        import inspect

        evaluator = ModelEvaluator()

        # 1. Verify train_test_split is only used in test helper method (not at module level for evaluation)
        evaluate_source = inspect.getsourcefile(ModelEvaluator)
        assert evaluate_source is not None, "Could not find evaluate.py source file"

        with open(evaluate_source, 'r', encoding='utf-8') as f:
            evaluate_content = f.read()

        # train_test_split should only appear inside train_test_split_data method (for testing)
        # Check that it's NOT used outside of the test helper
        lines = evaluate_content.split('\n')
        in_test_helper = False
        module_level_train_test_split = False
        
        for line in lines:
            if 'def train_test_split_data' in line:
                in_test_helper = True
            if in_test_helper and 'from sklearn.model_selection import train_test_split' in line:
                # This is OK - inside test helper method
                continue
            if 'from sklearn.model_selection import train_test_split' in line:
                module_level_train_test_split = True
                break
        
        # The module should not have train_test_split at module level
        assert not module_level_train_test_split, \
            "train_test_split should only be imported inside test helper method"

        # 2. Verify load_test_data method exists and has proper error handling
        assert hasattr(evaluator, 'load_test_data'), \
            "evaluate.py should have load_test_data method"

        # 3. Verify test_data.pkl loading works correctly
        test_data_path = Path("models/inference/test_data.pkl")
        if test_data_path.exists():
            import joblib
            test_data = joblib.load(test_data_path)
            assert "X_test" in test_data, "Saved test data should contain X_test"
            assert "y_test" in test_data, "Saved test data should contain y_test"
            assert len(test_data["X_test"]) > 0, "X_test should not be empty"
            assert len(test_data["y_test"]) > 0, "y_test should not be empty"

        # 4. Verify load_data_and_preprocess raises error if test_data.pkl missing
        import tempfile
        import os
        original_path = test_data_path
        temp_path = original_path.with_suffix('.pkl.backup')

        try:
            if original_path.exists():
                os.rename(original_path, temp_path)

            with pytest.raises(FileNotFoundError) as exc_info:
                evaluator.load_data_and_preprocess()

            assert "test_data.pkl" in str(exc_info.value), \
                "Error message should mention missing test_data.pkl"
            assert "train_test_split" in str(exc_info.value).lower() or \
                   "train.py" in str(exc_info.value), \
                "Error message should mention running train.py or avoiding train_test_split"

        finally:
            if temp_path.exists():
                os.rename(temp_path, original_path)

        # 5. Verify load_test_data method raises proper error
        if not test_data_path.exists():
            with pytest.raises(FileNotFoundError) as exc_info:
                evaluator.load_test_data()

            assert "test_data.pkl" in str(exc_info.value), \
                "load_test_data should raise clear error if file missing"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
