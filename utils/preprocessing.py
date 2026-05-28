import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Data preprocessor for credit scoring dataset.

    Handles loading, cleaning, encoding, and scaling of features.
    """

    NUMERIC_FEATURES = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "cb_person_cred_hist_length",
    ]

    CATEGORICAL_FEATURES = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
        "region",
    ]

    REGIONAL_RISK_MULTIPLIERS = {
        "МОСКВА": 0.9,
        "САНКТ-ПЕТЕРБУРГ": 0.95,
        "МОСКОВСКАЯ_ОБЛАСТЬ": 1.0,
        "НОВОСИБИРСК": 1.05,
        "ЕКАТЕРИНБУРГ": 1.05,
        "КАЗАНЬ": 1.05,
        "НИЖНИЙ_НОВГОРОД": 1.1,
        "ЧЕЛЯБИНСК": 1.1,
        "ОМСК": 1.15,
        "САМАРА": 1.1,
        "КРАСНОДАР": 1.05,
        "УРАЛ": 1.0,
        "СИБИРЬ": 1.1,
        "ДАЛЬНИЙ_ВОСТОК": 1.15,
        "ДРУГИЕ_РЕГИОНЫ": 1.2,
    }

    CATEGORY_MAPPING = {
        "person_home_ownership": {
            "OWN": "Собственное",
            "RENT": "Аренда",
            "MORTGAGE": "Ипотека",
            "OTHER": "Другое",
        },
        "loan_intent": {
            "EDUCATION": "Образование",
            "MEDICAL": "Медицина",
            "VENTURE": "Бизнес",
            "DEBTCONSOLIDATION": "Рефинансирование",
            "PERSONAL": "Личные нужды",
            "HOMEIMPROVEMENT": "Ремонт жилья",
        },
        "cb_person_default_on_file": {
            "N": "Нет",
            "Y": "Да",
        },
        "region": {
            "MOSCOW": "МОСКВА",
            "ST_PETERSBURG": "САНКТ-ПЕТЕРБУРГ",
            "MOSCOW_OBLAST": "МОСКОВСКАЯ_ОБЛАСТЬ",
            "NOVOSIBIRSK": "НОВОСИБИРСК",
            "EKATERINBURG": "ЕКАТЕРИНБУРГ",
            "KAZAN": "КАЗАНЬ",
            "NIZHNY_NOVGOROD": "НИЖНИЙ_НОВГОРОД",
            "CHELYABINSK": "ЧЕЛЯБИНСК",
            "OMSK": "ОМСК",
            "SAMARA": "САМАРА",
            "KRASNODAR": "КРАСНОДАР",
            "URAL_REGION": "УРАЛ",
            "SIBERIA": "СИБИРЬ",
            "FAR_EAST": "ДАЛЬНИЙ_ВОСТОК",
            "OTHER_REGIONS": "ДРУГИЕ_РЕГИОНЫ",
        },
    }

    REVERSE_CATEGORY_MAPPING = {
        "person_home_ownership": {v: k for k, v in CATEGORY_MAPPING["person_home_ownership"].items()},
        "loan_intent": {v: k for k, v in CATEGORY_MAPPING["loan_intent"].items()},
        "cb_person_default_on_file": {v: k for k, v in CATEGORY_MAPPING["cb_person_default_on_file"].items()},
        "region": {v: k for k, v in CATEGORY_MAPPING["region"].items()},
    }

    TARGET = "loan_status"

    def __init__(self, default_region: str = "ДРУГИЕ_РЕГИОНЫ"):
        self.scaler = StandardScaler()
        self.one_hot_encoder = OneHotEncoder(
            sparse_output=False, handle_unknown="ignore"
        )
        self.feature_names = None
        self._numeric_features = self.NUMERIC_FEATURES.copy()
        self._categorical_features = self.CATEGORICAL_FEATURES.copy()
        self.imputation_values = None
        self.outlier_threshold = 10.0
        self.default_region = default_region

    def convert_to_russian(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert categorical values from English to Russian.

        Args:
            df: Input DataFrame with English categorical values

        Returns:
            DataFrame with Russian categorical values
        """
        df_converted = df.copy()
        for feature, mapping in self.CATEGORY_MAPPING.items():
            if feature in df_converted.columns:
                df_converted[feature] = df_converted[feature].map(
                    lambda x: mapping.get(x, x) if pd.notna(x) else x
                )
        return df_converted

    def convert_to_english(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert categorical values from Russian to English.

        Args:
            df: Input DataFrame with Russian categorical values

        Returns:
            DataFrame with English categorical values
        """
        df_converted = df.copy()
        for feature, mapping in self.REVERSE_CATEGORY_MAPPING.items():
            if feature in df_converted.columns:
                df_converted[feature] = df_converted[feature].map(
                    lambda x: mapping.get(x, x) if pd.notna(x) else x
                )
        return df_converted

    def get_russian_category(self, feature: str, english_value: str) -> str:
        """Get Russian label for an English categorical value.

        Args:
            feature: Feature name
            english_value: English value

        Returns:
            Russian label
        """
        if feature in self.CATEGORY_MAPPING:
            return self.CATEGORY_MAPPING[feature].get(english_value, english_value)
        return english_value

    def get_region_risk(self, region: str) -> float:
        """Get risk multiplier for a region.

        Args:
            region: Region name (in Russian or English)

        Returns:
            Risk multiplier
        """
        if region in self.REGIONAL_RISK_MULTIPLIERS:
            return self.REGIONAL_RISK_MULTIPLIERS[region]
        if region in self.REVERSE_CATEGORY_MAPPING.get("region", {}):
            english_region = self.REVERSE_CATEGORY_MAPPING["region"][region]
            return self.REGIONAL_RISK_MULTIPLIERS.get(english_region, 1.0)
        return self.REGIONAL_RISK_MULTIPLIERS.get(self.default_region, 1.0)

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load data from CSV file.

        Args:
            filepath: Path to CSV file

        Returns:
            DataFrame with loaded data
        """
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        return df

    def clean_data(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Clean data by handling missing values and outliers.

        Args:
            df: Input DataFrame
            fit: If True, apply outlier filtering for training data and compute
                 imputation values. If False, use stored imputation values.

        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data")

        original_len = len(df)
        df = df.copy()

        if "loan_percent_income" in df.columns:
            df = df.drop(columns=["loan_percent_income"])
            logger.info("Dropped loan_percent_income column (data leakage prevention)")

        extra_columns = ["region_name_ru", "loan_intent_ru"]
        for col in extra_columns:
            if col in df.columns:
                df = df.drop(columns=[col])
                logger.info(f"Dropped extra column: {col}")

        if "region" not in df.columns:
            df["region"] = self.default_region
            logger.info(f"Added default region column: {self.default_region}")
        else:
            missing_regions = df["region"].isna().sum()
            if missing_regions > 0:
                df["region"] = df["region"].fillna(self.default_region)
                logger.info(
                    f"Filled {missing_regions} missing region values with '{self.default_region}'"
                )

        features_with_missing = ["person_emp_length", "loan_int_rate"]

        if fit:
            # Training mode: compute and store imputation values
            self.imputation_values = {}
            for feature in features_with_missing:
                if feature in df.columns:
                    median_value = df[feature].median()
                    self.imputation_values[feature] = median_value
                    logger.info(
                        f"Stored imputation value for '{feature}': {median_value:.4f}"
                    )

        # Apply imputation (using stored values if in inference mode)
        for feature in features_with_missing:
            if feature in df.columns:
                missing_count = df[feature].isna().sum()
                if missing_count > 0:
                    if fit or self.imputation_values is None:
                        impute_value = df[feature].median()
                    else:
                        impute_value = self.imputation_values.get(
                            feature, df[feature].median()
                        )

                    df[feature] = df[feature].fillna(impute_value)
                    logger.info(
                        f"Imputed {missing_count} missing values in '{feature}' "
                        f"with value={impute_value:.4f}"
                    )

        if fit:
            # Apply outlier filtering only during training
            # Remove unreasonable ages (>100 or <18)
            age_filter = (df["person_age"] >= 18) & (df["person_age"] <= 100)
            df = df.loc[age_filter].copy()
            logger.info(f"Age filter: kept {len(df)} rows")

            # Remove unreasonable income (negative)
            income_filter = df["person_income"] >= 0
            df = df.loc[income_filter].copy()
            logger.info(f"Income filter: kept {len(df)} rows")

            # Remove loan amount greater than threshold x income (training only)
            loan_filter = (
                df["loan_amnt"] <= df["person_income"] * self.outlier_threshold
            )
            df = df.loc[loan_filter].copy()
            logger.info(
                f"Loan amount filter (>{self.outlier_threshold}x income): kept {len(df)} rows"
            )

            logger.info(
                f"After cleaning: {len(df)} rows (removed {original_len - len(df)} rows)"
            )
        else:
            # During inference: cap outliers instead of removing rows
            # This ensures we can make predictions for all incoming data
            df["person_age"] = df["person_age"].clip(lower=18, upper=100)
            df["person_income"] = df["person_income"].clip(lower=0)
            # Cap loan_amnt to avoid extreme values but don't remove rows
            max_loan = df["person_income"] * self.outlier_threshold
            df["loan_amnt"] = np.where(
                df["loan_amnt"] > max_loan, max_loan, df["loan_amnt"]
            )
            logger.info(f"Inference cleaning: capped outliers, kept all {len(df)} rows")

        return df

    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical features using One-Hot Encoding.

        Args:
            df: Input DataFrame
            fit: If True, fit encoders; if False, use existing encoders

        Returns:
            DataFrame with encoded categorical features
        """
        df_encoded = df.copy()

        categorical_data = df_encoded[self.CATEGORICAL_FEATURES]

        if fit:
            encoded_array = self.one_hot_encoder.fit_transform(categorical_data)
        else:
            encoded_array = self.one_hot_encoder.transform(categorical_data)

        encoded_feature_names = self.one_hot_encoder.get_feature_names_out(
            self.CATEGORICAL_FEATURES
        )
        df_encoded = df_encoded.drop(columns=self.CATEGORICAL_FEATURES)
        for i, name in enumerate(encoded_feature_names):
            df_encoded[name] = encoded_array[:, i]

        logger.info(
            f"Encoded {len(self.CATEGORICAL_FEATURES)} categorical features into "
            f"{len(encoded_feature_names)} binary features"
        )

        return df_encoded

    def scale_numeric(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numeric features using StandardScaler.

        Args:
            df: Input DataFrame
            fit: If True, fit scaler; if False, use existing scaler

        Returns:
            DataFrame with scaled numeric features
        """
        df_scaled = df.copy()

        existing_features = [
            f for f in self._numeric_features if f in df_scaled.columns
        ]

        if fit:
            df_scaled[existing_features] = self.scaler.fit_transform(
                df_scaled[existing_features]
            )
        else:
            df_scaled[existing_features] = self.scaler.transform(
                df_scaled[existing_features]
            )

        return df_scaled

    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Full preprocessing pipeline.

        Args:
            df: Input DataFrame
            fit: If True, fit preprocessors and apply outlier filtering;
                 if False, use existing preprocessors and cap outliers.

        Returns:
            Preprocessed DataFrame
        """
        df = self.clean_data(df, fit=fit)
        df = self.encode_categorical(df, fit=fit)
        df = self.scale_numeric(df, fit=fit)

        if fit:
            self.feature_names = [col for col in df.columns if col != self.TARGET]

        return df

    def get_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:  # type: ignore[return-value]
        """Separate features and target.

        Args:
            df: Input DataFrame

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        features: pd.DataFrame = df[self.feature_names]  # type: ignore[assignment]
        target: pd.Series = df[self.TARGET]  # type: ignore[assignment]
        return features, target

    def train_test_split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into train and test sets.

        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of test set
            random_state: Random seed
            stratify: Whether to stratify by target

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        stratify_param = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_param,
        )
        X_train = pd.DataFrame(X_train, columns=X.columns) if not isinstance(X_train, pd.DataFrame) else X_train  # type: ignore[arg-type]
        X_test = pd.DataFrame(X_test, columns=X.columns) if not isinstance(X_test, pd.DataFrame) else X_test  # type: ignore[arg-type]
        y_train = pd.Series(y_train) if not isinstance(y_train, pd.Series) else y_train  # type: ignore[arg-type]
        y_test = pd.Series(y_test) if not isinstance(y_test, pd.Series) else y_test  # type: ignore[arg-type]
        return X_train, X_test, y_train, y_test

    def save_preprocessor(self, filepath: str):
        """Save preprocessor components to file.

        Args:
            filepath: Path to save preprocessor
        """
        preprocessor_data = {
            "scaler": self.scaler,
            "one_hot_encoder": self.one_hot_encoder,
            "feature_names": self.feature_names,
            "numeric_features": self._numeric_features,
            "categorical_features": self._categorical_features,
            "imputation_values": self.imputation_values,
            "outlier_threshold": self.outlier_threshold,
            "default_region": self.default_region,
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor_data, filepath)
        logger.info(f"Saved preprocessor to {filepath}")

    def load_preprocessor(self, filepath: str):
        """Load preprocessor components from file.

        Args:
            filepath: Path to preprocessor file
        """
        preprocessor_data = joblib.load(filepath)
        self.scaler = preprocessor_data["scaler"]
        self.one_hot_encoder = preprocessor_data["one_hot_encoder"]
        self.feature_names = preprocessor_data["feature_names"]
        self._numeric_features = preprocessor_data["numeric_features"]
        self._categorical_features = preprocessor_data["categorical_features"]
        self.imputation_values = preprocessor_data.get("imputation_values", {})
        self.outlier_threshold = preprocessor_data.get("outlier_threshold", 10.0)
        self.default_region = preprocessor_data.get("default_region", "ДРУГИЕ_РЕГИОНЫ")
        logger.info(f"Loaded preprocessor from {filepath}")
        logger.info(f"Loaded imputation values: {self.imputation_values}")
        logger.info(f"Loaded outlier threshold: {self.outlier_threshold}")
        logger.info(f"Loaded default region: {self.default_region}")


def main():
    """Main function to test preprocessing pipeline."""
    preprocessor = DataPreprocessor()

    # Check if data file exists
    data_path = Path(__file__).parent.parent / "data" / "raw" / "credit_data.csv"

    if not data_path.exists():
        logger.error(f"Data file not found at {data_path}")
        logger.info("Please place credit_data.csv in data/raw/ directory")
        return

    # Load and preprocess data
    df = preprocessor.load_data(str(data_path))
    df_processed = preprocessor.preprocess(df, fit=True)

    X, y = preprocessor.get_features_target(df_processed)

    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")

    # Save preprocessor
    output_path = (
        Path(__file__).parent.parent / "models" / "inference" / "preprocessor.pkl"
    )
    preprocessor.save_preprocessor(str(output_path))


if __name__ == "__main__":
    main()
